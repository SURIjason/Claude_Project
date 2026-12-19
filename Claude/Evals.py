import json
from pathlib import Path
from google.genai import types
from Claude import add_user_message, chat, generate

FOLDER = Path(__file__).parent


def strip_fences(text):
    """Removes a surrounding ``` code fence (Gemini doesn't support prefill)"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    return text.strip()


def ask(prompt, system, json_output=False):
    """Sends one prompt to the model and returns the reply text"""
    messages = []
    add_user_message(messages, prompt)
    return chat(messages, system=system, json_output=json_output)


def ask_json(prompt, system):
    """Same as ask, but reads the reply as JSON"""
    return json.loads(strip_fences(ask(prompt, system, json_output=True)))


class PromptEvaluator:
    """Generates test cases for a prompt, runs them and grades the answers"""

    def generate_dataset(self, task_description, prompt_inputs_specs, output_file, num_cases):
        """Creates test cases and saves them to output_file"""
        prompt = f"""
Create {num_cases} varied test cases for evaluating a prompt.

The prompt's task:
{task_description}

Inputs each test case needs:
{json.dumps(prompt_inputs_specs, indent=2)}

Reply with only a JSON array of {num_cases} objects with these keys:
"prompt_inputs": object with exactly these keys: {list(prompt_inputs_specs)}
"solution_criteria": list of strings, what a good answer must do for these inputs
"""
        dataset = ask_json(prompt, system="You generate evaluation datasets. Reply with only raw JSON.")

        with open(FOLDER / output_file, "w") as f:
            json.dump(dataset, f, indent=2)
        return dataset

    def grade(self, test_case, output):
        """Asks the model to score the answer from 1 to 10"""
        prompt = f"""
Evaluate the answer for this person against the criteria.

Person:
{json.dumps(test_case["prompt_inputs"], indent=2)}

Criteria:
{json.dumps(test_case["solution_criteria"], indent=2)}

Answer:
{output}

Breaking a dietary restriction means a score of 3 or lower.

Reply with only a JSON object with these keys:
"strengths": list of strings
"weaknesses": list of strings
"reasoning": string
"score": number from 1 to 10
"""
        return ask_json(prompt, system="You are a strict nutrition reviewer. Reply with only raw JSON.")

    def run_evaluation(self, run_prompt_function, dataset_file):
        """Runs every test case, then prints the results and average score"""
        with open(FOLDER / dataset_file) as f:
            dataset = json.load(f)

        results = []
        for number, test_case in enumerate(dataset, start=1):
            print(f"Case {number} of {len(dataset)}: writing meal plan...", flush=True)
            output = run_prompt_function(test_case["prompt_inputs"])
            print(f"Case {number} of {len(dataset)}: grading...", flush=True)
            grade = self.grade(test_case, output)
            results.append({
                "prompt_inputs": test_case["prompt_inputs"],
                "output": output,
                "score": grade["score"],
                "reasoning": grade["reasoning"],
            })

        print(json.dumps(results, indent=2))
        if results:
            average = sum(r["score"] for r in results) / len(results)
            print(f"Average score: {average:.1f} / 10")
        return results


def run_prompt(prompt_inputs):
    """The prompt being tested. Edit this to try to improve the score."""
    prompt = f"""
Write a one day meal plan for me.

Height: {prompt_inputs["height"]} cm
Weight: {prompt_inputs["weight"]} kg
Goal: {prompt_inputs["goal"]}
Dietary restrictions: {prompt_inputs["restrictions"]}
"""
    return ask(prompt, system="You are a helpful nutritionist.")


evaluator = PromptEvaluator()

# Uncomment to create new test cases (overwrites meal_dataset.json)
# print("Generating test cases...", flush=True)
# evaluator.generate_dataset(
#     task_description="Write a one day meal plan for me",
#     prompt_inputs_specs={
#         "height": "Height in cm",
#         "weight": "Weight in kg",
#         "goal": "Goal of the person",
#         "restrictions": "Dietary restrictions of the person",
#     },
#     output_file="meal_dataset.json",
#     num_cases=3,
# )

evaluator.run_evaluation(run_prompt, dataset_file="meal_dataset.json")

#tools and schemas
from datetime import datetime


def get_current_datetime(date_format="%Y-%m-%d %H:%M:%S"):
    if not date_format:
        raise ValueError("date_format cannot be empty")
    return datetime.now().strftime(date_format)


# the schema tells the model what the function does and which inputs it takes
get_current_datetime_schema = types.FunctionDeclaration(
    name="get_current_datetime",
    description="Returns the current local date and time as a formatted string. "
    "Use it whenever the answer depends on the current date or time.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "date_format": {
                "type": "string",
                "description": "Python strftime format, for example %H:%M:%S",
            }
        },
        "required": [],
    },
)


def chat_with_tools(messages):
    """Sends the messages, runs any tool the model asks for, returns the final text"""
    config = types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=[get_current_datetime_schema])]
    )

    for _ in range(5):  # stop if the model keeps asking for tools
        response = generate(messages, config)
        # keep the model's reply exactly as received, including the tool request
        if not response.candidates or not response.candidates[0].content:
            raise RuntimeError("The model returned no reply (it may have been blocked)")
        messages.append(response.candidates[0].content)

        if not response.function_calls:
            return response.text

        results = []
        for call in response.function_calls:
            print(f"Tool call: {call.name}({call.args})")
            try:
                if call.name != "get_current_datetime":
                    raise ValueError(f"Unknown tool: {call.name}")
                output = {"result": get_current_datetime(**(call.args or {}))}
            except Exception as e:
                output = {"error": str(e)}  # lets the model see what went wrong
            # the id matches the result to the model's request
            results.append(types.Part(
                function_response=types.FunctionResponse(
                    id=call.id, name=call.name, response=output
                )
            ))
        messages.append(types.Content(role="user", parts=results))

    raise RuntimeError("Too many tool calls")


#messages block
messages = []
add_user_message(messages, "What is the exact time, format HH:MM:SS?")
print(chat_with_tools(messages))

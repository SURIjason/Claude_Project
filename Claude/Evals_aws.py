import ast
import json
import re
from pathlib import Path
from Claude import add_user_message, chat

def strip_fences(text):
    """Removes a surrounding ``` code fence (Gemini doesn't support prefill)"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    return text.strip()

def run_prompt(test_case):
    """Merges the prompt and test case input, then returns the result"""
    prompt = f"""
Please solve the following task:

{test_case["task"]}
"""

    messages = []
    add_user_message(messages, prompt)
    output = chat(messages, system="You solve AWS coding tasks. Reply with only the raw Python, JSON, or Python regex. No explanations and no markdown fences.")
    return strip_fences(output)

def grade_by_model(test_case, output):
    """Asks the model to score the solution from 1 to 10"""
    eval_prompt = f"""
You are an expert AWS code reviewer. Evaluate the solution to the task below.

Task:
{test_case["task"]}

Solution:
{output}

Reply with only a JSON object with these keys:
"strengths": list of strings
"weaknesses": list of strings
"reasoning": string
"score": number from 1 to 10
"""
    messages = []
    add_user_message(messages, eval_prompt)
    text = chat(messages, system="You grade code. Reply with only raw JSON.")
    return json.loads(strip_fences(text))

def validate_json(text):
    try:
        json.loads(text.strip())
        return 10
    except json.JSONDecodeError:
        return 0

def validate_python(text):
    try:
        ast.parse(text.strip())
        return 10
    except SyntaxError:
        return 0

def validate_regex(text):
    try:
        re.compile(text.strip())
        return 10
    except re.error:
        return 0

def grade_syntax(output, test_case):
    if test_case["format"] == "json":
        return validate_json(output)
    if test_case["format"] == "python":
        return validate_python(output)
    return validate_regex(output)

def run_test_case(test_case):
    """Calls run_prompt and returns the output"""
    output = run_prompt(test_case)
    model_grade = grade_by_model(test_case, output)
    model_score = model_grade["score"]
    syntax_score = grade_syntax(output, test_case)

    score = (model_score + syntax_score) / 2

    return{
        "output": output,
        "test_case": test_case,
        "score": score,
        "reasoning": model_grade["reasoning"],
    }

def run_eval(dataset):
    """Loads the dataset and runs each test case, returning the results"""
    results = []
    for test_case in dataset:
        result = run_test_case(test_case)
        results.append(result)
    return results

class PromptEvaluator:
    """Holds a dataset and an eval function, and reports the results"""
    def __init__(self, dataset, evals):
        self.dataset = dataset
        self.evals = evals

    def generate_dataset(self, task_description, prompt_inputs_specs, output_file, num_cases):
        """Creates prompt test cases and saves them separately from the AWS dataset."""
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
        messages = []
        add_user_message(messages, prompt)
        text = chat(
            messages,
            system="You generate evaluation datasets. Reply with only raw JSON.",
            json_output=True,
        )
        dataset = json.loads(strip_fences(text))
        with open(Path(__file__).parent / output_file, "w") as f:
            json.dump(dataset, f, indent=2)
        return dataset

    def run(self):
        """Runs the eval, prints each result and the average score"""
        results = self.evals(self.dataset)
        print(json.dumps(results, indent=2))
        if results:
            average = sum(r["score"] for r in results) / len(results)
            print(f"Average score: {average:.1f} / 10")
        return results

if __name__ == "__main__":
    with open(Path(__file__).parent / "dataset.json", "r") as f:
        dataset = json.load(f)

    #Prompt Evaluator
    evaluator = PromptEvaluator(dataset=dataset, evals=run_eval)
    evaluator.run()

    dataset = evaluator.generate_dataset(
        task_description="Write a one day meal plan for me",
        prompt_inputs_specs={
            "height": "Height in cm",
            "weight": "Weight in kg",
            "goal": "Goal of the person",
            "restrictions": "Dietary restrictions of the person",
        },
        output_file="generated_meal_dataset.json",
        num_cases=3,
    )

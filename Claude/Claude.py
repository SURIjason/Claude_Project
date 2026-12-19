# run this in terminal "python3 -m pip install google-genai python-dotenv"
def add_user_message(message, text):
    user_message ={"role": "user", "parts": [{"text": text}]}
    message.append(user_message)

def add_assistant_message(message, text):
    assistant_message = {"role": "model", "parts": [{"text": text}]}
    message.append(assistant_message)

from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()  # loads GEMINI_API_KEY from the .env file
client = genai.Client(
    http_options={
        "api_version": "v1beta",
        "timeout": 120000,  # give up on a request after 120 seconds (milliseconds)
        "retry_options": {"attempts": 2},  # retries if the server is busy (503)
    }
)
def generate(contents, config):
    """Tries the main model first, then the backup if it's busy or out of quota"""
    for model in ["gemini-flash-latest", "gemini-flash-lite-latest"]:
        try:
            return client.models.generate_content(
                model=model, contents=contents, config=config
            )
        except errors.APIError as e:
            if e.code not in (429, 503):  # 429 = out of quota, 503 = busy
                raise
            print(f"{model} unavailable (error {e.code})")
    raise SystemExit("Both models are unavailable. Try again later.")

def chat(message, system=None, stop_sequences=None, json_output=False):
    if system is None:
        system = "You are a pateient math tutor. You will answer the questions in a simple and easy to understand way. You will also provide examples if needed. You will not answer any questions that are not related to math. If you do not know the answer, you will say 'I don't know'. You will not make up answers."
    config = {
        "temperature": 0.7,  # 0 = consistent, 2 = creative
        "system_instruction": system,
        "stop_sequences": stop_sequences or [],
    }
    if json_output:
        config["response_mime_type"] = "application/json"  # reply must be JSON
    return generate(message, config).text

def run_demo():
    #make a starting list of messages
    message = []

    #add question
    add_user_message(message, "Define Quantam computing in one sentence?")

    #pass the list
    answer = chat(message)
    print(answer)

    #take answer and add assistant message to the list
    add_assistant_message(message, answer)

    print(message)

    #follow message from user
    add_user_message(message, "Another sentence please")

    answer = chat(message)
    print(answer)

    #solve simple math problem
    add_user_message(message, "What is 5x+3=2 solve for x?")
    answer = chat(message)
    print(answer)

#generate dataset
import json

def generate_dataset():
    prompt = """
Generate an evaluation dataset for a prompt evaluation. The dataset will be used to evaluate prompts that generate Python, JSON, or Regex specifically for AWS-related tasks. Generate an array of JSON objects, each representing task that requires Python, JSON, or a Regex to complete.

Example output:
```json
[
  {
    "task": "Description of task",
  },
  ...additional
]
```

* Focus on tasks that can be solved by writing a single Python function, a single JSON object, or a single regex
* Focus on tasks that do not require writing much code

Please generate 3 objects.
"""
    messages = []
    add_user_message(messages, prompt)
    text = chat(
        messages,
        system="You generate evaluation datasets. Output only what is asked.",
    )
    # Gemini has no prefill, so strip the ```json ... ``` fence if present
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]  # drop the opening ```json line
        text = text.rsplit("```", 1)[0]  # drop the closing fence
    return json.loads(text)

if __name__ == "__main__":
    run_demo()
    dataset = generate_dataset()
    print(dataset)
    with open("dataset.json", "w") as f:
        json.dump(dataset, f, indent=2)

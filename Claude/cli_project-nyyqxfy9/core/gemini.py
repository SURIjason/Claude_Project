from google import genai
from google.genai import types


class Gemini:
    """Drop-in replacement for the Claude service, backed by the Gemini API.

    Messages are stored as `types.Content` objects (roles: "user" / "model").
    """

    def __init__(self, model: str, api_key: str | None = None):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def add_user_message(self, messages: list, message):
        """`message` is a plain string or a list of `types.Part`."""
        if isinstance(message, str):
            parts = [types.Part.from_text(text=message)]
        else:
            parts = list(message)
        messages.append(types.Content(role="user", parts=parts))

    def add_assistant_message(self, messages: list, message):
        """`message` is a GenerateContentResponse or a plain string."""
        if isinstance(message, str):
            messages.append(
                types.Content(
                    role="model", parts=[types.Part.from_text(text=message)]
                )
            )
        else:
            # Keep the model's content as-is (preserves thought signatures).
            messages.append(message.candidates[0].content)

    def text_from_message(self, message) -> str:
        if not message.candidates or not message.candidates[0].content:
            return ""
        parts = message.candidates[0].content.parts or []
        return "\n".join(p.text for p in parts if p.text and not p.thought)

    def function_calls(self, message) -> list[types.FunctionCall]:
        return message.function_calls or []

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
    ):
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=8000,
            stop_sequences=stop_sequences or None,
            system_instruction=system,
            # We run the tool loop ourselves in Chat.run
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )

        if tools:
            config.tools = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t["name"],
                            description=t["description"],
                            parameters_json_schema=t["input_schema"],
                        )
                        for t in tools
                    ]
                )
            ]

        return self.client.models.generate_content(
            model=self.model, contents=messages, config=config
        )

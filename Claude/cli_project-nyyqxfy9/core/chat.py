from core.gemini import Gemini
from mcp_client import MCPClient
from core.tools import ToolManager
from google.genai import types


class Chat:
    def __init__(self, claude_service: Gemini, clients: dict[str, MCPClient]):
        self.claude_service: Gemini = claude_service
        self.clients: dict[str, MCPClient] = clients
        self.messages: list[types.Content] = []

    async def _process_query(self, query: str):
        self.claude_service.add_user_message(self.messages, query)

    async def run(
        self,
        query: str,
    ) -> str:
        final_text_response = ""

        await self._process_query(query)

        while True:
            response = self.claude_service.chat(
                messages=self.messages,
                tools=await ToolManager.get_all_tools(self.clients),
            )

            self.claude_service.add_assistant_message(self.messages, response)

            function_calls = self.claude_service.function_calls(response)
            if function_calls:
                print(self.claude_service.text_from_message(response))
                tool_result_parts = await ToolManager.execute_tool_requests(
                    self.clients, function_calls
                )

                self.claude_service.add_user_message(
                    self.messages, tool_result_parts
                )
            else:
                final_text_response = self.claude_service.text_from_message(
                    response
                )
                break

        return final_text_response

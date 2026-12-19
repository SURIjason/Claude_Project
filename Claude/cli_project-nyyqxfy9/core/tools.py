import json
from typing import Optional, Literal
from mcp.types import CallToolResult, Tool, TextContent
from mcp_client import MCPClient
from google.genai import types


class ToolManager:
    @classmethod
    async def get_all_tools(cls, clients: dict[str, MCPClient]) -> list[Tool]:
        """Gets all tools from the provided clients."""
        tools = []
        for client in clients.values():
            tool_models = await client.list_tools()
            tools += [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.inputSchema,
                }
                for t in tool_models
            ]
        return tools

    @classmethod
    async def _find_client_with_tool(
        cls, clients: list[MCPClient], tool_name: str
    ) -> Optional[MCPClient]:
        """Finds the first client that has the specified tool."""
        for client in clients:
            tools = await client.list_tools()
            tool = next((t for t in tools if t.name == tool_name), None)
            if tool:
                return client
        return None

    @classmethod
    def _build_tool_result_part(
        cls,
        name: str,
        text: str,
        status: Literal["success"] | Literal["error"],
    ) -> types.Part:
        """Builds a function-response part for Gemini."""
        key = "error" if status == "error" else "result"
        return types.Part.from_function_response(
            name=name, response={key: text}
        )

    @classmethod
    async def execute_tool_requests(
        cls,
        clients: dict[str, MCPClient],
        function_calls: list[types.FunctionCall],
    ) -> list[types.Part]:
        """Executes Gemini function calls against the provided clients."""
        tool_result_parts: list[types.Part] = []
        for call in function_calls:
            tool_name = call.name
            tool_input = dict(call.args or {})

            client = await cls._find_client_with_tool(
                list(clients.values()), tool_name
            )

            if not client:
                tool_result_parts.append(
                    cls._build_tool_result_part(
                        tool_name, "Could not find that tool", "error"
                    )
                )
                continue

            try:
                tool_output: CallToolResult | None = await client.call_tool(
                    tool_name, tool_input
                )
                items = tool_output.content if tool_output else []
                content_list = [
                    item.text for item in items if isinstance(item, TextContent)
                ]
                tool_result_part = cls._build_tool_result_part(
                    tool_name,
                    json.dumps(content_list),
                    "error"
                    if tool_output and tool_output.isError
                    else "success",
                )
            except Exception as e:
                error_message = f"Error executing tool '{tool_name}': {e}"
                print(error_message)
                tool_result_part = cls._build_tool_result_part(
                    tool_name, error_message, "error"
                )

            tool_result_parts.append(tool_result_part)
        return tool_result_parts

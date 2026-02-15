"""A command‑line tool that forwards a user prompt to the OpenAI (OpenRouter) API.
It demonstrates how an assistant can call tools (read, write, bash) to interact with the local file system.
This version is split into small, well‑named functions and includes extensive comments so a non‑technical reader can follow what is happening.
"""

import argparse
import os
import json
import subprocess
from pathlib import Path

# The OpenAI client is imported lazily inside a function so that the module can be imported without pulling in heavy dependencies unless they are needed.
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration – read from environment variables.
# ---------------------------------------------------------------------------
API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    default="https://openrouter.ai/api/v1",
)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_api_key() -> str:
    """Return the OpenRouter API key or raise a clear error.
    The original script raised a RuntimeError if the key was missing; we keep that behaviour but provide a more helpful message.
    """
    if not API_KEY:
        raise RuntimeError(
            "Environment variable OPENROUTER_API_KEY is not set. "
            "Set it to your OpenRouter API key before running the tool."
        )
    return API_KEY


def create_client() -> OpenAI:
    """Instantiate the OpenAI client using the configured base URL.
    The client is the object that talks to the remote model.  By keeping the creation in its own function we make the `main` logic easier to read.
    """
    return OpenAI(api_key=get_api_key(), base_url=BASE_URL)


def build_initial_messages(user_prompt: str) -> list[dict]:
    """Create the first two messages sent to the model.
    1. A system message that tells the model it can use the `read`, `write`, and `bash` tools.
    2. The user‑provided prompt (the `-p` argument on the command line).
    """
    return [
        {
            "role": "system",
            "content": (
                "You are a helpful coding assistant with DIRECT access to the file system. "
                "Never claim you cannot see files; instead, use your provided 'read', "
                "'write', and 'bash' tools to interact with the user's environment."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]


def define_tools() -> list[dict]:
    """Return the list of tool specifications that the model may call.
    The schema follows the OpenAI function‑calling format.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read and return the contents of a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path to the file to read",
                        },
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path of the file to write to",
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to write to the file",
                        },
                    },
                    "required": ["file_path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The command to execute",
                        },
                    },
                    "required": ["command"],
                },
            },
        },
    ]


def execute_tool(name: str, args: dict) -> str:
    """Run the requested tool and return a human‑readable result.
    Supported tools are ``read``, ``write`` and ``bash``.  Errors are caught and reported as a string so the model can react gracefully.
    """
    try:
        if name == "read":
            # ``Path`` makes it easy to work with file paths in a cross‑platform way.
            file_path = Path(args["file_path"]).expanduser()
            return file_path.read_text()
        elif name == "write":
            file_path = Path(args["file_path"]).expanduser()
            file_path.write_text(args["content"]) 
            return f"Successfully wrote to {file_path}"
        elif name == "bash":
            # ``subprocess.run`` captures stdout and stderr for us.
            result = subprocess.run(
                args["command"],
                shell=True,
                capture_output=True,
                text=True,
            )
            return f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        else:
            return f"Unknown tool: {name}"
    except Exception as exc:  # pragma: no cover – defensive programming
        return f"Error while executing {name}: {exc}"


def process_assistant_message(
    client: OpenAI,
    assistant_message,
    messages: list[dict],
    tools: list[dict],
) -> bool:
    """Handle a message that may contain tool calls.
    Returns ``True`` if the conversation should continue, ``False`` otherwise.
    """
    # Extract tool calls in a way that works for both dicts and pydantic models.
    if isinstance(assistant_message, dict):
        tool_calls = assistant_message.get("tool_calls")
        content = assistant_message.get("content")
    else:
        tool_calls = getattr(assistant_message, "tool_calls", None)
        content = getattr(assistant_message, "content", None)

    if not tool_calls:
        if content:
            print(content)
        return False

    for tool_call in tool_calls:
        # ``tool_call`` may be a model or a dict.
        if isinstance(tool_call, dict):
            function = tool_call.get("function")
            tool_id = tool_call.get("id")
        else:
            function = getattr(tool_call, "function", None)
            tool_id = getattr(tool_call, "id", None)

        # Extract name and arguments.
        if isinstance(function, dict):
            name = function.get("name")
            args_json = function.get("arguments")
        else:
            name = getattr(function, "name", None)
            args_json = getattr(function, "arguments", None)

        tool_args = json.loads(args_json) if args_json else {}
        result = execute_tool(name, tool_args)

        # Append a *tool* message that contains the result of the call.
        messages.append({
            "role": "tool",
            "tool_call_id": tool_id,
            "content": result,
        })

    # After handling all tool calls we keep the conversation alive.
    return True


def main() -> None:
    """Entry point for the command‑line interface.
    The function parses the ``-p`` argument (the user prompt), builds the initial message list, and then enters a loop where it asks the model for a response, possibly executes tools, and repeats until the model replies with a plain answer.
    """
    parser = argparse.ArgumentParser(description="OpenRouter coding assistant")
    parser.add_argument("-p", required=True, help="Prompt to send to the model")
    args = parser.parse_args()

    client = create_client()
    messages = build_initial_messages(args.p)
    tools = define_tools()

    while True:
        # Ask the model for the next turn.  The ``tools`` argument enables function‑calling.
        response = client.chat.completions.create(
            model="openrouter/aurora-alpha",
            messages=messages,
            tools=tools,
        )
        assistant_msg = response.choices[0].message
        messages.append(assistant_msg)

        # Decide whether we need to continue looping.
        if not process_assistant_message(client, assistant_msg, messages, tools):
            break

if __name__ == "__main__":
    # ``main`` is only executed when the file is run as a script.
    main()

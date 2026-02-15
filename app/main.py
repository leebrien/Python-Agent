import argparse
import os
import sys
import json
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "user", "content": args.p}]
    
    tools = [
        {
            "type": "function", 
            "function": {
                "name": "read",
                "description": "Read and return the contents of a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "The path to the file to read"}
                    },
                    "required": ["file_path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "The path of the file to write to"},
                        "content": {"type": "string", "description": "The content to write to the file"}
                    },
                    "required": ["file_path", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "The command to execute"}
                    },
                    "required": ["command"]
                }
            }
        }
    ]

    while True:
        response = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools
        )

        assistant_message = response.choices[0].message
        messages.append(assistant_message)

        if not assistant_message.tool_calls:
            if assistant_message.content:
                print(assistant_message.content)
            break

        for tool_call in assistant_message.tool_calls:
            name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            result_content = ""

            try:
                if name == "read":
                    with open(func_args["file_path"], "r") as f:
                        result_content = f.read()
                
                elif name == "write":
                    with open(func_args["file_path"], "w") as f:
                        f.write(func_args["content"])
                    result_content = f"Successfully wrote to {func_args['file_path']}"
                
                elif name == "bash":
                    process = subprocess.run(
                        func_args["command"],
                        shell=True,
                        capture_output=True,
                        text=True
                    )
                    result_content = f"STDOUT:\n{process.stdout}\nSTDERR:\n{process.stderr}"
            
            except Exception as e:
                result_content = f"Error: {str(e)}"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result_content
            })

if __name__ == "__main__":
    main()
import argparse
import os
import sys
import json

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
    
    # tool definitions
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
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            
            result_content = ""

            if function_name == "read":
                try:
                    with open(function_args["file_path"], "r") as f:
                        result_content = f.read()
                except Exception as e:
                    result_content = f"Error reading file: {str(e)}"

            elif function_name == "write":
                try:
                    with open(function_args["file_path"], "w") as f:
                        f.write(function_args["content"])
                    result_content = f"Successfully wrote to {function_args['file_path']}"
                except Exception as e:
                    result_content = f"Error writing file: {str(e)}"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result_content
            })

if __name__ == "__main__":
    main()
from tools.search import search_text
from tools.python import execute_code

import torch


PYTHON_CHAT_MESSAGE_TEMPLATE = "Based on the following reasoning steps AND input prompt, you need to provide the appropriate input to the {tool_type} tool to find relevant information:\n\n{all_steps}\n\n In this case, you must provide all the code to execute in a python environment. Please provide only the code to execute, without any explanations or comments."
WEB_SEARCH_CHAT_MESSAGE_TEMPLATE = "Based on the following reasoning steps AND input prompt, you need to provide the appropriate input to the {tool_type} tool to find relevant information:\n\n{all_steps}\n\n In this case, you must provide a concise query for the tool."

def call_tool(model, tokenizer, tool_type, all_steps, device):
    chat = [
        {"role": "system", "content": "You are a helpful assistant that can call tools to help an another LLM find relevant information."},
        {"role": "user", "content": WEB_SEARCH_CHAT_MESSAGE_TEMPLATE.format(tool_type=tool_type, all_steps=all_steps) if tool_type == "WEB SEARCH" else PYTHON_CHAT_MESSAGE_TEMPLATE.format(tool_type=tool_type, all_steps=all_steps)}
    ]

    tokenized_input = tokenizer.apply_chat_template(
        chat, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt",
        enable_thinking=False
    ).to(device)

    with torch.no_grad():
        tool_query_tokens = model.generate(
            **tokenized_input, 
            max_new_tokens=50, 
            do_sample=False, 
            tokenizer=tokenizer,
            pad_token_id=tokenizer.eos_token_id
        )

        output = tokenizer.decode(tool_query_tokens[0], skip_special_tokens=True)
        tool_query = output.split("User:")[-1].strip()  # Extract the query part after "User:"
        print(f"\n[TOOL QUERY GENERATED]: {tool_query}\n")

    # Call the selected tool with the generated query
    if tool_type == "WEB SEARCH":
        tool_response = search_text(tool_query)
    if tool_type == "PYTHON":
        tool_response = execute_code(tool_query)

    return tool_response
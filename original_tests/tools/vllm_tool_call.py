from vllm import SamplingParams
from tools.search import search_text
from tools.python import execute_code

import torch


PYTHON_CHAT_MESSAGE_TEMPLATE = "Based on the following reasoning steps AND input prompt, you need to provide the appropriate input to the {tool_type} tool to find relevant information:\n\n{all_steps}\n\n In this case, you must provide all the code to execute in a python environment. Please provide only the code to execute, without any explanations or comments."
WEB_SEARCH_CHAT_MESSAGE_TEMPLATE = "Based on the following reasoning steps AND input prompt, you need to provide the appropriate input to the {tool_type} tool to find relevant information:\n\n{all_steps}\n\n In this case, you must provide a concise query for the tool."


def call_tool(model, tokenizer, tool_type, all_steps, device=None):
    """
    Same logic as before.
    Just vLLM-based generation.
    """

    # if tool_type == "WEB SEARCH":
    #     user_prompt = WEB_SEARCH_CHAT_MESSAGE_TEMPLATE.format(
    #         tool_type=tool_type,
    #         all_steps=all_steps
    #     )
    # else:
    #     user_prompt = PYTHON_CHAT_MESSAGE_TEMPLATE.format(
    #         tool_type=tool_type,
    #         all_steps=all_steps
    #     )

    # chat = [
    #     {"role": "system", "content": "You are a helpful assistant that can call tools to help another LLM find relevant information."},
    #     {"role": "user", "content": user_prompt}
    # ]

    # # Build string prompt (not tensor)
    # tokenized = tokenizer.apply_chat_template(
    #     chat,
    #     tokenize=True,
    #     add_generation_prompt=True,
    #     return_tensors="pt",
    #     enable_thinking=False
    # )

    # prompt_text = tokenizer.decode(tokenized[0], skip_special_tokens=False)

    # sampling_params = SamplingParams(
    #     temperature=0.0,   # deterministic like before
    #     max_tokens=50,
    # )

    # outputs = model.generate([prompt_text], sampling_params)
    # generated_text = outputs[0].outputs[0].text

    # full_output = prompt_text + generated_text

    # # Extract query exactly like before
    # tool_query = full_output.split("User:")[-1].strip()

    # print(f"\n[TOOL QUERY GENERATED]: {tool_query}\n")

    # Call tool (unchanged logic)
    if tool_type == "WEB SEARCH":
        tool_response = search_text(all_steps)
    elif tool_type == "PYTHON":
        tool_response = execute_code(all_steps)
    else:
        raise ValueError("Unsupported tool type")

    return tool_response

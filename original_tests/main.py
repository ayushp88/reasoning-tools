import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import copy
from tools.tool_call import call_tool
from tqdm import tqdm

# --- Configuration ---
MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"  # The specific model you requested
DEVICE = "cuda"
ROLLOUTS = 20
MAX_THOUGHT_STEPS = 5
TEMP_ROLLOUT = 0.7
TEMP_MAIN = 0.0


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True).to(DEVICE)
dataset = load_dataset("a-m-team/AM-Math-Difficulty-RL", split="train")

def get_final_answer_from_rollout(current_tensor):
    """
    Forces the model to stop thinking and provide a final answer 
    based on the existing CoT.
    """    
    with torch.no_grad():
        out = model.generate(current_tensor, max_new_tokens=1, do_sample=False)
    
   # Get the newly generated token and decode it to get the final answer
    new_token_id = out[0, -1].item()  # Get the last generated token ID
    final_answer = tokenizer.decode([new_token_id], skip_special_tokens=True).strip()  # Decode and clean up the final answer
    return final_answer

def calculate_Mn(context_tensor, ground_truth, k=ROLLOUTS, remaining_steps=MAX_THOUGHT_STEPS, current_step=0):
    """
    Simulates K completions from the current partial CoT.
    Returns fraction of completions that eventually reach the ground truth.
    """
    hits = 0
    for _ in range(k):
        context_current = context_tensor.clone()
        for step_i in range(remaining_steps):
            with torch.no_grad():
                rollout_out = model.generate(
                    context_current,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=tokenizer.eos_token_id
                )
            suffix_text = f"</think> This was step {step_i+current_step} of thinking. I must remember to output the answer at step {MAX_THOUGHT_STEPS}. <think>"
            suffix_ids = tokenizer(suffix_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)["input_ids"]

            # Concatenate along the sequence dimension (dim=1)
            context_current = torch.cat([rollout_out, suffix_ids], dim=1)

        full_thought_context = tokenizer.decode(context_current[0], skip_special_tokens=False)
        full_thought_context += "</think> I need to output a final answer now based on all the previous reasoning steps. The correct options are A, B, C, or D. I should only one single letter as the output now. Answer:"
        context_tensorized = tokenizer(full_thought_context, return_tensors="pt").to(DEVICE)
        final_answer = get_final_answer_from_rollout(context_tensorized["input_ids"])
        print("Final Answer from Rollout:", final_answer)
            
        if ground_truth.lower() in final_answer.lower():
            hits += 1
    return hits / k

def run_CoT(question, answer):
    M_n = []
    sys_prompt = "You will be given a question that you will need to solve in multiple CoT steps. Your final output needs to be a single option."

    chat = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question + "You must provide a single final answer (options A, B, C, or D) based on your reasoning. Do not provide any additional reasoning or explanation, just the final answer."}
    ]

    # Initialize Context
    initial_tokens = tokenizer.apply_chat_template(
        chat, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt"
    ).to(DEVICE)

    for step_i in tqdm(range(MAX_THOUGHT_STEPS)):
        output = model.generate(
            initial_tokens,
            max_new_tokens=128,
            do_sample=False,
            tokenizer=tokenizer,
            pad_token_id=tokenizer.eos_token_id
        )

        mn = calculate_Mn(output, answer, k=ROLLOUTS, remaining_steps=MAX_THOUGHT_STEPS - step_i, current_step=step_i)
        print(f"Step {step_i+1}: M_n = {mn:.2f}")

        M_n.append(mn)
        initial_tokens = copy.deepcopy(output)

    return M_n

def run_tool_CoT(question, answer):
    M_n = []
    sys_prompt = "You will be given a question that you will need to solve in multiple CoT steps. Your final output needs to be a single answer, not a long string."

    chat = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question}
    ] 

    initial_tokens = tokenizer.apply_chat_template(
        chat, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt"
    ).to(DEVICE)   

    for step_i in tqdm(range(MAX_THOUGHT_STEPS)):
        output = model.generate(
            initial_tokens,
            max_new_tokens=128,
            do_sample=False,
            tokenizer=tokenizer,
            pad_token_id=tokenizer.eos_token_id
        )

        mn = calculate_Mn(output, answer, k=ROLLOUTS, remaining_steps=MAX_THOUGHT_STEPS - step_i, current_step=step_i)
        print(f"Step {step_i+1}: M_n = {mn:.2f}")

        if(mn < M_n[-1]):
            current_context = tokenizer.decode(output[0], skip_special_tokens=False)
            input_context = "Question: " + question + "\nCurrent Reasoning Steps:\n" + current_context
            tool_response = call_tool(model, tokenizer, "WEB SEARCH", input_context, DEVICE)
            print(f"Tool called! New info added to context: {tool_response.strip()}")

            current_context += "<|im_end>\n<|im_start|>user\nSince your reasoning is struggling, I called a web search tool to get some additional information that might be helpful for your reasoning. Here is the new information I got from the tool:\n" + tool_response.strip() + "\nPlease use this new information to continue your reasoning and provide a final answer at the end. Remember, you need to provide a single final answer (options A, B, C, or D) based on your reasoning. Do not provide any additional reasoning or explanation, just the final answer.<|im_end|>\n<|im_start|>assistant<think>\n"
            initial_tokens = tokenizer(current_context, return_tensors="pt").to(DEVICE)["input_ids"]

        M_n.append(mn)
        initial_tokens = copy.deepcopy(output)

    return M_n


def plots(mt_tools, steps, mt_baseline, fig_name):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Baseline
    axes[0].plot(steps, mt_baseline, 'r-o', linewidth=2, label='Standard CoT')
    axes[0].set_title('Standard LLM')
    axes[0].set_xlabel('Reasoning Steps (t)')
    axes[0].set_ylabel('$M_t$ (Prob of Correctness)')
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].legend()

    # Plot 2: Tool Augmented
    axes[1].plot(steps, mt_tools, 'g-o', linewidth=2, label='Tool-Augmented')
    axes[1].set_title('Tool-Augmented')
    axes[1].set_xlabel('Reasoning Steps (t)')
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, linestyle='--', alpha=0.6)
    axes[1].legend()

    # Plot 3: Comparison
    axes[2].plot(steps, mt_baseline, 'r--', linewidth=2, alpha=0.5, label='Standard CoT')
    axes[2].plot(steps, mt_tools, 'g-', linewidth=2, label='Tool-Augmented')
    axes[2].set_title('Progress')
    axes[2].set_xlabel('Reasoning Steps (t)')
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(True, linestyle='--', alpha=0.6)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(fig_name)
    

def run():
    num = 0
    for example in dataset.shuffle(seed=42).select(range(1)):
        num += 1
        question = example["prompt"]
        question = question[0]["content"].split("Let's think step by step and output the final answer")[0].strip()  # Extract the question part before the CoT prompt
        answer = example["reward_model"]["ground_truth"]

        print(f"\n--- New Example ---\nQuestion: {question}\nGround Truth: {answer}\n")

        # --- Baseline CoT (No Tools) ---
        # You need to get M_n for each CoT step and store it for plotting later
        m_n_baseline = run_CoT(question, answer)

        # --- Tool-Augmented CoT ---
        # Similar to baseline but after each step, call the tool and then if the M_n has decreased, call the tool.
        m_n_tool = run_tool_CoT(question, answer)

        # --- Plotting ---
        # Plot M_n over time for both scenarios on the same graph to visualize the difference.
        steps = range(1, len(m_n_baseline) + 1)
        plots(m_n_tool, steps, m_n_baseline, f"example_{num}.png")



run()

        

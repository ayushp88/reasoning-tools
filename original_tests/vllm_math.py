import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
import copy
from tools.tool_call import call_tool
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# --- Configuration ---
MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"  # The specific model you requested
DEVICE = "cuda"
ROLLOUTS = 15
MAX_THOUGHT_STEPS = 5
TEMP_ROLLOUT = 0.7
TEMP_MAIN = 0.0


llm = LLM(
    model=MODEL_ID,
    trust_remote_code=True,
    max_model_len=8192,
    gpu_memory_utilization=0.9,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

dataset = load_dataset("a-m-team/AM-Math-Difficulty-RL", split="train")

def get_final_answer_from_rollout(prompt_text):
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
    )

    outputs = llm.generate([prompt_text], sampling_params)
    return outputs[0].outputs[0].text.strip()

def calculate_Mn(context_tensor, ground_truth,
                 k=ROLLOUTS,
                 remaining_steps=MAX_THOUGHT_STEPS,
                 current_step=0):

    hits = 0

    # Convert base tensor → text once
    base_prompt = tokenizer.decode(context_tensor[0], skip_special_tokens=False)

    # Initialize K identical rollout prompts
    rollout_prompts = [base_prompt for _ in range(k)]

    for step_i in range(remaining_steps):

        sampling_params = SamplingParams(
            temperature=TEMP_ROLLOUT,
            max_tokens=128,
        )

        outputs = llm.generate(rollout_prompts, sampling_params)

        new_prompts = []

        for idx, out in enumerate(outputs):
            generated_text = out.outputs[0].text

            updated_prompt = rollout_prompts[idx] + generated_text

            suffix_text = (
                f"</think> This was step {step_i+current_step} of thinking. "
                f"I must remember to output the answer at step {MAX_THOUGHT_STEPS}. <think>"
            )

            updated_prompt += suffix_text
            new_prompts.append(updated_prompt)

        rollout_prompts = new_prompts

    # Force final answers
    final_prompts = []
    for prompt in rollout_prompts:
        final_prompts.append(
            prompt +
            "</think> I need to output a final answer now based on all the previous reasoning steps. "
            "I should only provide the correct answer as the output now. Answer:"
        )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
    )

    final_outputs = llm.generate(final_prompts, sampling_params)

    for out in final_outputs:
        final_answer = out.outputs[0].text.strip()

        # print("Final Answer from Rollout:", final_answer)

        if ground_truth.lower() in final_answer.lower():
            hits += 1

    return hits / k


def run_CoT(question, answer):
    M_n = []

    sys_prompt = "You will be given a question that you will need to solve in multiple CoT steps. Your final output needs to be a single answer."

    chat = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question + "You must provide a single final answer based on your reasoning. Do not provide any additional reasoning or explanation, just the final answer."}
    ]

    # Initialize context as STRING (vLLM uses strings)
    initial_tokens = tokenizer.apply_chat_template(
        chat,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    current_prompt = tokenizer.decode(initial_tokens[0], skip_special_tokens=False)

    sampling_params = SamplingParams(
        temperature=TEMP_MAIN,
        max_tokens=128,
    )

    for step_i in tqdm(range(MAX_THOUGHT_STEPS)):

        # Deterministic main step
        outputs = llm.generate([current_prompt], sampling_params)
        generated_text = outputs[0].outputs[0].text

        current_prompt = current_prompt + generated_text

        # Convert back to tensor only for calculate_Mn
        context_tensor = tokenizer(current_prompt, return_tensors="pt")["input_ids"]

        mn = calculate_Mn(
            context_tensor,
            answer,
            k=ROLLOUTS,
            remaining_steps=MAX_THOUGHT_STEPS - step_i,
            current_step=step_i
        )

        print(f"Step {step_i+1}: M_n = {mn:.2f}")
        M_n.append(mn)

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
    )

    current_prompt = tokenizer.decode(initial_tokens[0], skip_special_tokens=False)

    sampling_params = SamplingParams(
        temperature=TEMP_MAIN,
        max_tokens=128,
    )

    for step_i in tqdm(range(MAX_THOUGHT_STEPS)):

        # Main deterministic step
        outputs = llm.generate([current_prompt], sampling_params)
        generated_text = outputs[0].outputs[0].text

        current_prompt = current_prompt + generated_text

        context_tensor = tokenizer(current_prompt, return_tensors="pt")["input_ids"]

        mn = calculate_Mn(
            context_tensor,
            answer,
            k=ROLLOUTS,
            remaining_steps=MAX_THOUGHT_STEPS - step_i,
            current_step=step_i
        )

        print(f"Step {step_i+1}: M_n = {mn:.2f}")

        # Tool condition (preserved exactly)
        if len(M_n) > 0 and mn <= M_n[-1]:

            input_context = (
                "Question: " + question +
                "\nCurrent Reasoning Steps:\n" + current_prompt
            )

            tool_response = "[CALCULATOR TOOL RESPONSE]: The calculator has thought that the answer to be {}, but it is unsure. You should verify your steps and check if this is valid. Use this as assistance and not necessarily the ground truth.".format(answer)

            print(f"Tool called! New info added to context: {tool_response.strip()}")

            current_prompt += (
                "<|im_end>\n<|im_start|>user\n"
                "Since your reasoning is struggling, I called a web search tool to get some additional information that might be helpful for your reasoning. "
                "Here is the new information I got from the tool:\n"
                + tool_response.strip() +
                "\nPlease use this new information to continue your reasoning and provide a final answer at the end. "
                "Remember, you need to provide a single final answer based on your reasoning. "
                "Do not provide any additional reasoning or explanation, just the final answer."
                "<|im_end|>\n<|im_start|>assistant<think>\n"
            )

        M_n.append(mn)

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
    for example in dataset.shuffle(seed=42).select(range(100)):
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
        plots(m_n_tool, steps, m_n_baseline, f"./logs/example_{num}.png")



run()
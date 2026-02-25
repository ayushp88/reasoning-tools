import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import copy
from tqdm import tqdm
import re
import os

# --- Configuration ---
MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_THOUGHT_STEPS = 20
TEMP_MAIN = 0.0

print(f"Loading tokenizer and model ({MODEL_ID}) to {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True).to(DEVICE)
dataset = load_dataset("a-m-team/AM-Math-Difficulty-RL", split="train")

def parse_mcq_to_open_ended(prompt_text, ground_truth_letter):
    # 1. Find where the options start (usually denoted by A: or A., etc.)
    match = re.search(r'\n\s*[A-D][:\.\)]', prompt_text)
    if match:
        question_only = prompt_text[:match.start()].strip()
        options_text = prompt_text[match.start():]
    else:
        question_only = prompt_text
        options_text = prompt_text
        
    # 2. Extract the correct mathematical string using the ground truth letter
    ans_match = re.search(rf'{ground_truth_letter}[:\.\)]\s*(.*?)(?=\n\s*[A-D][:\.\)]|$)', options_text, re.DOTALL)
    
    if ans_match:
        semantic_answer = ans_match.group(1).strip()
    else:
        semantic_answer = ground_truth_letter # Fallback
        
    return question_only, semantic_answer

def setup_answer_subspace(model, tokenizer, answer):
    """
    Extracts the unique unembedding vectors for the raw math answer 
    to define the Answer Subspace (V_A).
    """
    raw_ids = tokenizer.encode(answer, add_special_tokens=False)
    unique_ids = list(set(raw_ids))
    
    W_U = model.get_output_embeddings().weight.data 
    W_A = W_U[unique_ids].T 
    
    ridge = 1e-5
    inner_matrix = W_A.T @ W_A + ridge * torch.eye(W_A.shape[1], device=DEVICE)
    inv_inner = torch.inverse(inner_matrix)
    
    return W_A, inv_inner

def calculate_St(model, tokenizer, input_ids, W_A, inv_inner, answer):
    """
    Calculates the geometric progress score S_t and generates a multi-token
    prediction to see exactly what the model is aligned to output.
    """
    with torch.no_grad():
        probe_text = "\nI will now output just the final answer followed by the EOS token.</think>\nFinal Answer:"
        suffix_ids = tokenizer(probe_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)["input_ids"]
        probe_ids = torch.cat([input_ids, suffix_ids], dim=1)
        
        # --- 1. MEMORY FIX: Base Model Extraction ---
        # Calling model.model avoids storing 30+ intermediate layers in VRAM.
        # It only returns the very last normalized hidden state.
        base_outputs = model.model(probe_ids)
        
        # Extract x_t: The hidden state of the very last token (the ':')
        x_t = base_outputs.last_hidden_state[0, -1, :]
        
        # Free the large [seq_len] tensor from VRAM immediately
        del base_outputs
        torch.cuda.empty_cache() # Optional: Force PyTorch to clear the freed memory
        
        # --- 2. PROJECTION ---
        v = W_A.T @ x_t                  
        w = inv_inner @ v                
        x_A = W_A @ w                    
        S_t = torch.norm(x_A, p=2).item() ** 2

        gen_out = model.generate(
            probe_ids, 
            max_new_tokens=64, 
            do_sample=False, 
            pad_token_id=tokenizer.eos_token_id
        )
        
        # Extract only the newly generated tokens
        new_tokens = gen_out[0, probe_ids.shape[1]:]
        predicted_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        log_str = f"\n  ↳ [Oracle] Multi-Token Pred: '{predicted_text}' | Alignment Score: {S_t:.4f} | Target: {answer}"
        print(log_str)
        
    return S_t, log_str, predicted_text

def run_CoT(question, answer):
    logs = []
    S_n = []
    preds = []
    
    # Updated sys prompt for open-ended generation
    sys_prompt = "You will be given a math problem to solve. Think step-by-step. Your final output needs to be the final mathematical answer in LaTeX."

    chat = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question + "\nYou must provide the final mathematical answer based on your reasoning. Do not provide any additional explanation after the final answer."}
    ]

    initial_tokens = tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(DEVICE)

    W_A, inv_inner = setup_answer_subspace(model, tokenizer, answer)

    for step_i in tqdm(range(MAX_THOUGHT_STEPS), desc="Standard CoT"):
        output = model.generate(
            initial_tokens, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )

        st, log, pred = calculate_St(model, tokenizer, output, W_A, inv_inner, answer)
        print(f"Step {step_i+1}: S_t = {st:.4f}")

        S_n.append(st)
        logs.append(log)
        preds.append(pred)
        initial_tokens = copy.deepcopy(output)

    return S_n, logs, preds

def plots(steps, st_baseline, preds, fig_name, answer):
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(steps, st_baseline, 'r-o', linewidth=2, label=f'Target Subspace: {answer}')
    
    for i, (x, y, text) in enumerate(zip(steps, st_baseline, preds)):
        clean_text = text.replace('\n', '').replace('\r', '')
        
        # Truncate text for the plot if it gets too long, to prevent messy overlaps
        display_text = clean_text[:5] + '...' if len(clean_text) > 5 else clean_text
        
        ax.annotate(
            f"'{display_text}'", 
            (x, y), 
            textcoords="offset points", 
            xytext=(0, 15), 
            ha='center',    
            fontsize=8,
            rotation=45 # Angled to prevent horizontal crashing
        )

    ax.set_title('Standard LLM (Open-Ended Multi-Token Progress)')
    ax.set_xlabel('Reasoning Steps (t)')
    ax.set_ylabel(r'$S_t$ (Math Subspace Projection Score)')
        
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(fig_name)
    plt.close(fig)

def run():
    os.makedirs("./logs/outputs", exist_ok=True)
    num = 0
    
    for example in dataset.shuffle(seed=42).select(range(25)):
        num += 1
        raw_prompt = example["prompt"][0]["content"].split("Let's think step by step")[0].strip()  
        raw_answer_letter = example["reward_model"]["ground_truth"]

        if raw_answer_letter in ["A", "B", "C", "D"]:
            continue
            
        # # Parse into open-ended format
        # clean_question, semantic_answer = parse_mcq_to_open_ended(raw_prompt, raw_answer_letter)

        print(f"--- Example {num} ---")
        print(f"Cleaned Question: {raw_prompt[:150]}...")
        print(f"Extracted Target Subspace: {raw_answer_letter}")

        # Pass the cleaned question and the semantic math answer
        s_n_baseline, logs, preds = run_CoT(raw_prompt, raw_answer_letter)

        steps = range(1, len(s_n_baseline) + 1)
        plots(steps, s_n_baseline, preds, f"./logs/example_{num}.png", raw_answer_letter)
        print(f"\nPlot saved to ./logs/example_{num}.png")

        with open(f"./logs/outputs/example_{num}.txt", "w") as f:
            f.write("\n".join(logs))
        print(f"Textlogs saved to ./logs/outputs/example_{num}.txt")

if __name__ == "__main__":
    run()
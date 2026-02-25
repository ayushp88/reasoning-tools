import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import copy
from tqdm import tqdm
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

def setup_answer_subspace(model, tokenizer, answer):
    """
    Extracts the unique unembedding vectors for the ground truth answer 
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

def calculate_St_all_layers(model, tokenizer, input_ids, W_A, inv_inner, answer):
    """
    Calculates the geometric progress score S_t across ALL intermediate layers.
    """
    with torch.no_grad():
        probe_text = "</think>\nFinal Answer:"
        suffix_ids = tokenizer(probe_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)["input_ids"]
        probe_ids = torch.cat([input_ids, suffix_ids], dim=1)
        
        # Ensure we ask the model to return all hidden states
        outputs = model(probe_ids, output_hidden_states=True)
        
        layer_scores = []
        
        # Iterate through all layers (0 is embeddings, 1 to L are transformer layers)
        for hidden_state in outputs.hidden_states:
            # Extract the vector for the final probe token (':')
            x_t_raw = hidden_state[0, -1, :]
            
            # Apply final norm
            # x_t_normed = final_norm(x_t_raw)
            
            # Calculate orthogonal projection
            v = W_A.T @ x_t_raw                
            w = inv_inner @ v                
            x_A = W_A @ w                    
            
            # Raw squared L2 norm
            S_t_layer = torch.norm(x_A, p=2).item() ** 2
            layer_scores.append(S_t_layer)
        
        # Get final model prediction for the prompt
        next_token_logits = outputs.logits[0, -1, :]
        predicted_token_id = torch.argmax(next_token_logits).item()
        predicted_text = tokenizer.decode([predicted_token_id])
        
        final_layer_score = layer_scores[-1]
        log_str = f"\n  ↳ [Oracle] Top Pred: '{predicted_text}' | Final Layer Score: {final_layer_score:.2f} | Correct Answer: {answer}"
        print(log_str)
        
    # Return the entire list of scores for this time step
    return layer_scores, log_str, predicted_text

def run_CoT(question, answer):
    logs = []
    S_n_matrix = [] # Will become a 2D list: [steps][layers]
    preds = []
    
    sys_prompt = "You will be given a question that you will need to solve in multiple CoT steps. Your final output needs to be a single final answer."

    chat = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question + "\nYou must provide a single final answer based on your reasoning. Do not provide any additional reasoning or explanation, just the final answer."}
    ]

    initial_tokens = tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(DEVICE)

    W_A, inv_inner = setup_answer_subspace(model, tokenizer, answer)

    for step_i in tqdm(range(MAX_THOUGHT_STEPS), desc="Standard CoT"):
        output = model.generate(
            initial_tokens, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )

        layer_scores, log, pred = calculate_St_all_layers(model, tokenizer, output, W_A, inv_inner, answer)
        print(f"Step {step_i+1}: Final S_t = {layer_scores[-1]:.2f}")

        S_n_matrix.append(layer_scores)
        logs.append(log)
        preds.append(pred)
        initial_tokens = copy.deepcopy(output)

    return S_n_matrix, logs, preds

def plots(steps, st_matrix, preds, fig_name, answer):
    # Convert list of lists to numpy array and transpose so layers are on the Y-axis
    # Shape becomes (num_layers, num_steps)
    st_matrix_np = np.array(st_matrix).T 
    
    fig, ax = plt.subplots(figsize=(14, 8))

    # Create the heatmap
    cax = ax.imshow(st_matrix_np, aspect='auto', origin='lower', cmap='viridis')
    cbar = fig.colorbar(cax, label=r'Raw Projection Score ($S_t$)')
    
    # Configure axes
    ax.set_xticks(np.arange(len(steps)))
    ax.set_xticklabels(steps)
    ax.set_ylabel('Transformer Layer')
    ax.set_xlabel('Reasoning Steps (t)')
    ax.set_title(f'Logit Lens: Layer-wise Geometric Progress (Target Subspace: {answer})')
    
    # Add the text annotations representing the model's final prediction at each step
    for i, text in enumerate(preds):
        clean_text = text.replace('\n', '').replace('\r', '')
        # Place text slightly above the top layer of the heatmap
        ax.text(i, st_matrix_np.shape[0] - 0.5, f"'{clean_text}'", 
                ha='center', va='bottom', rotation=45, fontsize=10, color='red', fontweight='bold')

    plt.tight_layout()
    plt.savefig(fig_name)
    plt.close(fig)

def run():
    os.makedirs("./logs/outputs", exist_ok=True)
    num = 0
    
    for example in dataset.shuffle(seed=42).select(range(250)):
        num += 1
        question = example["prompt"][0]["content"].split("Let's think step by step and output the final answer")[0].strip()  
        raw_answer_letter = example["reward_model"]["ground_truth"]

        if raw_answer_letter not in ["A", "B", "C", "D"]:
            continue

        print(f"\n{'-'*40}")
        print(f"--- Example {num} ---")
        print(f"Question Snippet: {question[:150]}...")
        print(f"Ground Truth Letter: {raw_answer_letter}")

        s_n_matrix, logs, preds = run_CoT(question, answer=raw_answer_letter)

        steps = range(1, len(s_n_matrix) + 1)
        plots(steps, s_n_matrix, preds, f"./logs/example_{num}.png", raw_answer_letter)
        print(f"\nPlot saved to ./logs/example_{num}.png")

        with open(f"./logs/outputs/example_{num}.txt", "w") as f:
            f.write("\n".join(logs))
        print(f"Textlogs saved to ./logs/outputs/example_{num}.txt\n")

if __name__ == "__main__":
    run()
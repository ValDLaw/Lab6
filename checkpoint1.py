import os
import openai
import numpy as np
import random
from dotenv import load_dotenv
from task1 import UCIHARSignals, LABEL_MAP
from task2 import format_prompt, get_llm_response


load_dotenv()
N_SAMPLES_TO_TEST = 20 


VALID_LABELS = set(LABEL_MAP.values())

def parse_cot_response(response_text):
    """
    A simple helper to find the last valid activity label
    mentioned in the CoT's detailed response.
    """
    if not response_text:
        return "ERROR"
        
    # split the response by lines and check the last few lines
    # in reverse order to find the final answer.
    lines = response_text.strip().split('\n')
    for line in reversed(lines):
        for label in VALID_LABELS:
            if label in line.upper():
                return label
    
    # if no label is found in the last lines, check the whole text
    for label in VALID_LABELS:
        if label in response_text.upper():
            return label
            
    return "UNKNOWN" # no label is found at all

# --- Load Client and Dataset ---
try:
    api_key = os.environ["POE_API_KEY"]
    client = openai.OpenAI(
        api_key=api_key,
        base_url="https://api.poe.com/v1"
    )
except KeyError:
    print("POE_API_KEY not found. Please check your .env file.")
    exit()


def get_llm_response(prompt_text, client):
    try:
        completion = client.chat.completions.create(
            model="GPT-4.1-mini",
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.0
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

DATASET_ROOT = r"./UCI_HAR_Dataset"

print("Loading test dataset...")
try:
    test_dataset = UCIHARSignals(DATASET_ROOT, 'test')
    print(f"Successfully loaded test dataset with {len(test_dataset)} samples.")
except FileNotFoundError:
    print(f"Error: Dataset not found at path: {DATASET_ROOT}")
    print("Please update the DATASET_ROOT variable in checkpoint1.py")
    exit()


print(f"\n--- Starting Checkpoint 1 Test ---")
print(f"Will test {N_SAMPLES_TO_TEST} random samples...\n")

random_indices = random.sample(range(len(test_dataset)), N_SAMPLES_TO_TEST)

direct_correct = 0
cot_correct = 0
results_log = []

for i, sample_index in enumerate(random_indices):
    
    x_sample, y_label_int, y_label_str = test_dataset[sample_index]
    
    print(f"--- Sample {i+1}/{N_SAMPLES_TO_TEST} (Index {sample_index}) ---")
    print(f"TRUE LABEL: {y_label_str}")

    # --- Test 1: Direct Answer ---
    direct_prompt = format_prompt(x_sample, style="direct")
    response_direct = get_llm_response(direct_prompt, client)
    pred_direct = response_direct.strip().upper() if response_direct else "ERROR"
    
    if pred_direct == y_label_str:
        direct_correct += 1
        print(f"Direct   -> {pred_direct} (Correct)")
    else:
        print(f"Direct   -> {pred_direct} (Incorrect)")

    # --- Test 2: Chain-of-Thought (CoT) ---
    cot_prompt = format_prompt(x_sample, style="cot")
    response_cot = get_llm_response(cot_prompt, client)
    
    pred_cot = parse_cot_response(response_cot)
    
    if pred_cot == y_label_str:
        cot_correct += 1
        print(f"CoT      -> {pred_cot} (Correct)")
    else:
        print(f"CoT      -> {pred_cot} (Incorrect)")
    print("-" * 20)

    results_log.append({
        "sample_index": sample_index,
        "true_label": y_label_str,
        "direct_prediction": pred_direct,
        "cot_prediction": pred_cot,
        "cot_full_response": response_cot
    })


# --- Final Report ---
print("\n--- Checkpoint 1 Results ---")

direct_accuracy = (direct_correct / N_SAMPLES_TO_TEST) * 100
cot_accuracy = (cot_correct / N_SAMPLES_TO_TEST) * 100

print(f"Direct Accuracy:   {direct_correct}/{N_SAMPLES_TO_TEST} = {direct_accuracy:.2f}%")
print(f"CoT Accuracy:      {cot_correct}/{N_SAMPLES_TO_TEST} = {cot_accuracy:.2f}%")

print("\n--- Example Responses for Report ---")
for i in range(min(3, N_SAMPLES_TO_TEST)):
    log = results_log[i]
    print(f"\n--- Example {i+1} (Sample {log['sample_index']}) ---")
    print(f"True Label: {log['true_label']}")
    print(f"Direct Prediction: {log['direct_prediction']}")
    print(f"CoT Prediction: {log['cot_prediction']}")
    print("--- Full CoT Response: ---")
    print(log['cot_full_response'])
    print("=" * 30)
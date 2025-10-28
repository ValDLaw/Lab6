import os
import openai
import numpy as np
from dotenv import load_dotenv
from task1 import UCIHARSignals, LABEL_MAP

load_dotenv()

'''
you have to have an .env file in the same folder as this script with your POE_API_KEY
you can use mine if you want
'''

try:
    api_key = os.environ["POE_API_KEY"]
except KeyError:
    print("POE_API_KEY not found.")
    print("Please make sure you have a .env file with your key.")
    exit()

client = openai.OpenAI(
    api_key=api_key,
    base_url="https://api.poe.com/v1"
)

# --- Prompt Formatting Function ---

DATA_FILES_NAMES = [
    "total_acc_x", "total_acc_y", "total_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z"
]

def format_prompt(sensor_data, location="Waist", style="direct"):
    """
    Creates a structured natural language prompt for the LLM.
    """
    
    # convert from tensor to numpy if needed
    if hasattr(sensor_data, 'numpy'):
        sensor_data = sensor_data.numpy()

    # create a string snippet of the data
    snippet_len = 10
    data_str = ""
    for i, name in enumerate(DATA_FILES_NAMES):
        snippet = ", ".join([f"{x:.2f}" for x in sensor_data[i, :snippet_len]])
        data_str += f"  {name}: [{snippet}, ...]\n"

    # get the list of candidate activities
    candidates = ", ".join(LABEL_MAP.values())

    # define the two different question styles for Checkpoint 1
    if style == 'cot':
        question = "Question: Which activity is being performed? First, analyze the sensor data patterns step-by-step and explain your reasoning. Then, conclude with the final activity label from the candidate list."
    else: # 'direct'
        question = "Question: Which activity is being performed? Respond with *only* the activity label from the candidate list."

    # assemble the final prompt using the template
    prompt = f"""
    Device: Smartphone
    Attached Location: {location}
    Candidate Activities: {{{candidates}}}

    Sensor Data (6 channels, first {snippet_len} readings):
    {data_str}
    {question}
    """
    return prompt

# --- API Call Function ---
def get_llm_response(prompt_text, client):
    print("Sending request to POE API...")
    try:
        completion = client.chat.completions.create(
            model="GPT-4.1-mini",
            messages=[
                {"role": "user", "content": prompt_text}
            ],
            temperature=0.0
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"An error occurred: {e}")
        return None


if __name__ == "__main__":
    DATASET_ROOT = r"./UCI_HAR_Dataset"
    
    print("Loading test dataset...")
    test_dataset = UCIHARSignals(DATASET_ROOT, 'test')
    
    x_sample, y_label_int, y_label_str = test_dataset[0]
    
    print(f"--- Loaded Sample 0: True Label is '{y_label_str}' ---")

    # --- Test 1: Direct Answer Prompt ---
    print("\n--- Testing Direct Answer Prompt ---")
    direct_prompt = format_prompt(x_sample, style="direct")
    print("--- Generated Prompt: ---")
    print(direct_prompt)
    
    response_direct = get_llm_response(direct_prompt, client)
    print("\n--- API Response (Direct): ---")
    print(response_direct)

    # --- Test 2: Chain-of-Thought (CoT) Prompt ---
    print("\n\n--- Testing Chain-of-Thought (CoT) Prompt ---")
    cot_prompt = format_prompt(x_sample, style="cot")
    print("--- Generated Prompt: ---")
    print(cot_prompt)
    
    response_cot = get_llm_response(cot_prompt, client)
    print("\n--- API Response (CoT): ---")
    print(response_cot)
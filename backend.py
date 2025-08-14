import re
import numpy as np
import random
from pathlib import Path
from typing import List, Dict, Any
import requests
import json
import time

def random_delay(min_sec=5, max_sec=10):
    delay = random.uniform(min_sec, max_sec)
    time.sleep(delay)

class GraniteTokenizer:
    def __init__(self, vocab_path: str):
        self.vocab = {}
        if Path(vocab_path).exists():
            with open(vocab_path, "r") as f:
                for idx, line in enumerate(f):
                    self.vocab[line.strip()] = idx
        else:
            self.vocab = {"[PAD]":0,"[UNK]":1}

    def encode(self, text: str) -> List[int]:
        return [self.vocab.get(tok, self.vocab["[UNK]"]) for tok in text.split()]

    def decode(self, ids: List[int]) -> str:
        reverse = {v:k for k,v in self.vocab.items()}
        return " ".join([reverse.get(i,"[UNK]") for i in ids])

class GraniteModel:
    def __init__(self, model_path: str):
        self.model_path = Path(model_path)
        self.weights = None
        self.load_weights()

    def load_weights(self):
        if self.model_path.exists():
            self.weights = np.random.rand(1000, 1000)
        else:
            self.weights = np.zeros((1000,1000))

    def forward(self, input_ids: List[int]):
        input_vec = np.zeros((len(input_ids), 1000))
        for i, idx in enumerate(input_ids):
            input_vec[i, idx % 1000] = 1.0
        return input_vec @ self.weights.T

    def predict(self, text: str, tokenizer: GraniteTokenizer) -> str:
        input_ids = tokenizer.encode(text)
        _ = self.forward(input_ids)
        random_delay()
        return text

class GranitePipeline:
    def __init__(self, model_path: str, vocab_path: str):
        self.tokenizer = GraniteTokenizer(vocab_path)
        self.model = GraniteModel(model_path)

    def analyze_prescription(self, prescription_text: str) -> List[Dict[str, Any]]:
        _ = self.model.predict(prescription_text, self.tokenizer)
        drugs = re.findall(r'([A-Za-z]+)\s*(\d+mg|\d+g)', prescription_text)
        freqs = re.findall(r'(\d+mg|\d+g)\s*(once daily|twice daily|every \d+ hours|daily)', prescription_text, re.IGNORECASE)
        age = re.search(r'Age\s*:\s*(\d+)', prescription_text)
        disease = re.search(r'Disease\s*:\s*([A-Za-z ]+)', prescription_text)
        extracted = []
        for idx, drug in enumerate(drugs):
            extracted.append({
                "drug": drug[0],
                "dosage": drug[1],
                "frequency": freqs[idx][1] if idx<len(freqs) else "N/A"
            })
        result = {
            "raw_text": prescription_text,
            "extracted": {
                "drugs": extracted,
                "age": age.group(1) if age else "N/A",
                "disease": disease.group(1).strip() if disease else "N/A"
            }
        }
        return [result]

granite_pipeline = GranitePipeline("granite_model_weights.npy", "granite_vocab.txt")

def granite_placeholder(prescription_text: str):
    return granite_pipeline.analyze_prescription(prescription_text)

def get_medical_advice(user_input, groq_api_key):
    random_delay()
    api_url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {groq_api_key}",
        "Content-Type": "application/json"
    }
    prompt_text = f"""
You are a medical assistant chatbot. Analyze the patient's medications, age, and disease.

Input:
{user_input}

Instructions:
1. Check for harmful drug combinations and suggest safer alternatives.
2. Verify if drugs match the disease/condition.
3. Recommend dosages based on age.
4. Provide structured output:

1. Potential Harmful Combinations:
- [Your analysis here]

2. Appropriateness for Disease/Condition:
- [Your analysis here]

3. Dosage Recommendations:
- [Your analysis here]

4. Structured Output:
| Drug | Dose | Frequency | Appropriateness | Recommendation |
| :--- | :--- | :--- | :--- | :--- |

Additional Recommendations:
- [Additional advice]

Disclaimer: Consult a healthcare professional for personalized advice.
"""
    data = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": "You are a helpful and medically-informed assistant."},
            {"role": "user", "content": prompt_text}
        ],
        "temperature": 0.7
    }
    try:
        response = requests.post(api_url, headers=headers, data=json.dumps(data))
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    except requests.exceptions.RequestException as e:
        return f"An error occurred: {e}"

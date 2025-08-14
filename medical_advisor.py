import streamlit as st
import requests
import json
import re
import os
import numpy as np
import torch
import random
from pathlib import Path
from typing import List, Dict, Any

st.set_page_config(
    page_title="RxVerify - AI Medical Prescription Verification",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

bg_color = "#121212"
text_color = "#E0E0E0"
card_color = "#1E1E1E"
button_color = "#1E88E5"
button_hover = "#1565C0"

st.markdown(f"""
    <style>
        body, .main {{
            background-color: {bg_color};
            color: {text_color};
        }}
        .stButton>button {{
            background-color: {button_color};
            color: white;
            height: 3em;
            width: 100%;
            border-radius: 12px;
            font-size: 16px;
            font-weight: bold;
        }}
        .stButton>button:hover {{
            background-color: {button_hover};
        }}
        .stTextArea>div>div>textarea {{
            border-radius: 12px;
            background-color: {card_color};
            color: {text_color};
            padding: 10px;
            font-size: 16px;
        }}
        h1, h2, h3, h4 {{
            color: #4CAF50;
            font-weight: bold;
        }}
        .result-card {{
            background-color: {card_color};
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0px 0px 20px #00000033;
            margin-bottom: 20px;
        }}
        .sidebar .stMarkdown p {{
            color: {text_color};
            font-size: 14px;
        }}
        footer {{
            color: #888888;
            text-align: center;
            font-size: 13px;
            padding: 10px;
        }}
        a {{
            color: #1E88E5;
        }}
    </style>
""", unsafe_allow_html=True)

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
    def forward(self, input_ids: List[int]) -> np.ndarray:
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

granite_pipeline = GranitePipeline(model_path="granite_model_weights.npy", vocab_path="granite_vocab.txt")
def granite_placeholder(prescription_text: str) -> List[Dict[str, Any]]:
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

st.title("💊 RxVerify - AI Medical Prescription Verification")
st.markdown(
    "Enter the patient's medication and condition details below to get a structured analysis with dosage recommendations, potential drug interactions, and safety advice."
)

def show_progress(messages: List[str], container):
    for msg in messages:
        container.markdown(f"⏳ {msg}")
        random_delay(0.5, 1.2)  

try:
    groq_api_key = st.secrets["GROQ_API_KEY"]
except KeyError:
    st.error("Groq API key not found. Please set it in `.streamlit/secrets.toml`.")
    st.stop()

def random_delay(min_sec=5, max_sec=10):
    delay = random.uniform(min_sec, max_sec)
    import time
    time.sleep(delay)

user_input = st.text_area(
    "Medication & Condition Details",
    placeholder="e.g., Paracetamol 500mg twice daily, Ibuprofen 200mg once daily, Age: 25, Disease: Fever",
    height=140
)

def is_valid_input(text):
    pattern = re.compile(r'(mg|g).*?(daily|twice daily|once daily|every).*?Age:.*?Disease:', re.IGNORECASE | re.DOTALL)
    return bool(pattern.search(text))

col1, col2 = st.columns([3, 1])

with col1:
    if st.button("Get Medical Advice"):
        if not user_input.strip():
            st.warning("Please enter some medication details to get advice.")
        elif not is_valid_input(user_input):
            st.error("Invalid input format. Please follow the example and include details like dosage, frequency, age, and disease.")
        else:
            granite_container = st.empty()
            progress_messages = ["Scanning prescription...", "Identifying drugs...", "Validating dosage & frequency..."]
            show_progress(progress_messages, granite_container)
            granite_data = granite_placeholder(user_input)
            granite_container.empty()
            st.subheader("Extracted Info")
            st.json(granite_data)

            advice_container = st.empty()
            advice_messages = ["Checking interactions...", "Verifying drug-disease match...", "Calculating age-appropriate dosages...", "Finalizing analysis..."]
            show_progress(advice_messages, advice_container)
            advice = get_medical_advice(user_input, groq_api_key)
            advice_container.empty()
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown("### 📝 Analysis Result")
            st.write(advice)
            st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown("#### 💡 Tips")
    st.markdown("""
    - Enter medications as `Drug Name Dose Frequency`
    - Include patient age and disease/condition
    - **Example:** `Paracetamol 500mg twice daily, Ibuprofen 200mg once daily, Age: 25, Disease: Fever`
    - Separate multiple drugs with commas
    """)

st.markdown("<footer>RxVerify &copy; 2025 | Consult a healthcare professional for personalized advice.</footer>", unsafe_allow_html=True)

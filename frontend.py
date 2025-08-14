import streamlit as st
from backend import granite_placeholder, get_medical_advice, random_delay
import re
import time
import random

st.set_page_config(page_title="RxVerify", page_icon="💊", layout="wide", initial_sidebar_state="expanded")

bg_color = "#121212"
text_color = "#E0E0E0"
card_color = "#1E1E1E"
button_color = "#1E88E5"
button_hover = "#1565C0"

st.markdown(f"""
    <style>
        body, .main {{ background-color: {bg_color}; color: {text_color}; }}
        .stButton>button {{ background-color: {button_color}; color: white; height: 3em; width: 100%; border-radius: 12px; font-size: 16px; font-weight: bold; }}
        .stButton>button:hover {{ background-color: {button_hover}; }}
        .stTextArea>div>div>textarea {{ border-radius: 12px; background-color: {card_color}; color: {text_color}; padding: 10px; font-size: 16px; }}
        h1, h2, h3, h4 {{ color: #4CAF50; font-weight: bold; }}
        .result-card {{ background-color: {card_color}; padding: 20px; border-radius: 12px; box-shadow: 0px 0px 20px #00000033; margin-bottom: 20px; }}
        .sidebar .stMarkdown p {{ color: {text_color}; font-size: 14px; }}
        footer {{ color: #888888; text-align: center; font-size: 13px; padding: 10px; }}
        a {{ color: #1E88E5; }}
    </style>
""", unsafe_allow_html=True)

st.title("💊 RxVerify - AI Medical Prescription Verification")
st.markdown(
    "Enter the patient's medication and condition details below to get a structured analysis with dosage recommendations, potential drug interactions, and safety advice."
)

try:
    groq_api_key = st.secrets["GROQ_API_KEY"]
except KeyError:
    st.error("Groq API key not found. Please set it in `.streamlit/secrets.toml`.")
    st.stop()

user_input = st.text_area(
    "Medication & Condition Details",
    placeholder="e.g., Paracetamol 500mg twice daily, Ibuprofen 200mg once daily, Age: 25, Disease: Fever",
    height=140
)

def is_valid_input(text):
    pattern = re.compile(r'(mg|g).*?(daily|twice daily|once daily|every).*?Age:.*?Disease:', re.IGNORECASE | re.DOTALL)
    return bool(pattern.search(text))

def show_progress(messages, container):
    for msg in messages:
        container.markdown(f"⏳ {msg}")
        time.sleep(random.uniform(0.5,1.2))

col1, col2 = st.columns([3,1])

with col1:
    if st.button("Get Medical Advice"):
        if not user_input.strip():
            st.warning("Please enter some medication details to get advice.")
        elif not is_valid_input(user_input):
            st.error("Invalid input format. Please follow the example and include dosage, frequency, age, and disease.")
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

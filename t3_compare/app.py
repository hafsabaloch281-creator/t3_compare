import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Encoder vs. Decoder Triage Comparison", layout="wide")
st.title("Encoder vs. Decoder Clinical Triage Comparison")

DEFAULT_DEPTS = {
    0: "Cardiology",
    1: "Dermatology",
    2: "Gastroenterology",
    3: "General Medicine",
}

results_path = Path(__file__).parent / "results.json"
results_data = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}

enc_default = results_data.get("encoder_model", {}).get("repo_id", "")
dec_default = results_data.get("decoder_model", {}).get("repo_id", "")

# User inputs for Hub repos (pre-filled from results.json if available, editable anytime)
col_cfg1, col_cfg2 = st.columns(2)
with col_cfg1:
    encoder_repo = st.text_input("Encoder HF Repo ID", value=enc_default).strip()
with col_cfg2:
    decoder_repo = st.text_input("Decoder (GPT-2) HF Repo ID", value=dec_default).strip()

@st.cache_resource
def load_classifier(repo_id: str, is_gpt2: bool = False):
    tok = AutoTokenizer.from_pretrained(repo_id)
    if is_gpt2 and tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForSequenceClassification.from_pretrained(repo_id)
    if is_gpt2 and mdl.config.pad_token_id is None:
        mdl.config.pad_token_id = tok.pad_token_id
    mdl.eval()
    return tok, mdl

def predict_text(text: str, tok, mdl):
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = mdl(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    id2label = {int(k): v for k, v in mdl.config.id2label.items()} if mdl.config.id2label else DEFAULT_DEPTS
    label_name = id2label.get(idx, DEFAULT_DEPTS.get(idx, f"Class {idx}"))
    return label_name, float(probs[idx])

# --- SINGLE USER INPUT BOX FOR SIDE-BY-SIDE PREDICTION ---
st.subheader("Side-by-Side Model Inference")
user_input = st.text_area(
    "Enter a patient message:",
    value="Patient reports sharp chest pain, shortness of breath, and high blood pressure.",
    height=100,
)

if st.button("Compare Models", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a patient message.")
    elif not encoder_repo or not decoder_repo:
        st.warning("Please provide both Encoder and Decoder Hugging Face repo IDs.")
    else:
        try:
            with st.spinner("Loading models from Hugging Face Hub..."):
                enc_tok, enc_mdl = load_classifier(encoder_repo, is_gpt2=False)
                dec_tok, dec_mdl = load_classifier(decoder_repo, is_gpt2=True)

            enc_dept, enc_conf = predict_text(user_input, enc_tok, enc_mdl)
            dec_dept, dec_conf = predict_text(user_input, dec_tok, dec_mdl)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Encoder (`triage-encoder-router`)")
                st.success(f"**Department:** {enc_dept}")
                st.metric("Confidence Score", f"{enc_conf:.2%}")
            with c2:
                st.markdown("### Decoder (`triage-decoder-gpt2`)")
                st.info(f"**Department:** {dec_dept}")
                st.metric("Confidence Score", f"{dec_conf:.2%}")
        except Exception as e:
            st.error(f"Error running prediction: {e}")

# --- BAR CHARTS FROM results.json ---
st.divider()
st.subheader("Benchmark Metrics from `results.json`")

if results_data:
    enc_info = results_data.get("encoder_model", {})
    dec_info = results_data.get("decoder_model", {})

    acc_df = pd.DataFrame({
        "Model": ["Encoder (DistilBERT)", "Decoder (GPT-2)"],
        "Accuracy": [enc_info.get("accuracy", 0.0), dec_info.get("accuracy", 0.0)],
    }).set_index("Model")

    time_df = pd.DataFrame({
        "Model": ["Encoder (DistilBERT)", "Decoder (GPT-2)"],
        "Training Time (s)": [enc_info.get("training_time_seconds", 0.0), dec_info.get("training_time_seconds", 0.0)],
    }).set_index("Model")

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**Test Accuracy**")
        st.bar_chart(acc_df)
    with b2:
        st.markdown("**Training Time (seconds)**")
        st.bar_chart(time_df)

    if results_data.get("engineering_decision"):
        st.markdown("**Engineering Decision**")
        st.write(results_data["engineering_decision"])
else:
    st.warning("`results.json` not found in `t3_compare/`.")

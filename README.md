# t3_compare
# Task 3: Encoder vs. Decoder Triage Comparison (`t3_compare`)

Compares the bidirectional encoder router (`triage-encoder-router`) against the fine-tuned causal decoder (`triage-decoder-gpt2`) on clinical department routing.

## Contents
- `app.py`: Streamlit app with one user text box, side-by-side predictions & confidence scores from both Hub models, and bar charts of Accuracy and Training Time from `results.json`.
- `results.json`: Evaluation metrics, training times, parameter counts, and engineering decision.
- `requirements.txt`: Python dependencies.

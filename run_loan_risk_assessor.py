#!/usr/bin/env python3
# =============================================================
# Model 6: Loan Risk Assessor
# File: run_loan_risk_assessor.py
# =============================================================
# What it does:
#   Takes 5 numerical features as input and outputs
#   a score from 0.0 to 1.0.
#   - Score < 0.5 → LOW RISK ✅
#   - Score ≥ 0.5 → HIGH RISK ❌
#
# Input features (features[0..4]):
#   [0] debt_ratio (0.0-1.0)
#   [1] missed_payments_norm (count/6)
#   [2] employment_instability (0=stable,1=unstable)
#   [3] loan_to_income (ratio)
#   [4] credit_age_inv (1 - years/10)
#
# Run:  py run_loan_risk_assessor.py
# Dep:  pip install onnxruntime numpy
# =============================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "loan_risk_assessor.onnx")

# ─── Load the model once at startup ───
print(f"\nLoading loan_risk_assessor.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model loaded successfully!\n")

def predict(features: list) -> dict:
    """
    Run inference on the model.

    Args:
        features: list of 5 float values

    Returns:
        dict with keys: score, label, confidence
    """
    # Shape the input as [1, 5] — one row, 5 columns
    x = np.array([features], dtype=np.float32)

    # Run model inference
    output = session.run(None, {"features": x})
    score = float(output[0][0][0])

    # Interpret the score
    if score >= 0.5:
        label = "HIGH RISK ❌"
    else:
        label = "LOW RISK ✅"

    confidence = score if score >= 0.5 else 1 - score
    bar = "█" * int(confidence * 20) + "░" * (20 - int(confidence * 20))

    return {"score": score, "label": label, "confidence": confidence, "bar": bar}


def display(result: dict, features: list, sample_label: str = ""):
    print("-" * 60)
    if sample_label:
        print(f"  Sample     : {sample_label}")
    print(f"  Features   : {features}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()


def run_demos():
    """Run built-in demo examples."""
    print("=" * 60)
    print(f"  Loan Risk Assessor — Demo Examples")
    print("=" * 60)
    samples = [
    {"label": "High risk applicant", "values": [0.8, 0.5, 1.0, 0.9, 0.8], "expected": "HIGH RISK"},
    {"label": "Safe applicant", "values": [0.1, 0.0, 0.0, 0.2, 0.2], "expected": "LOW RISK"},
    {"label": "Moderate risk", "values": [0.5, 0.3, 0.5, 0.5, 0.5], "expected": "HIGH RISK"},
    ]
    for s in samples:
        result = predict(s["values"])
        display(result, s["values"], s["label"])


def run_interactive():
    """Interactive mode: type your own feature values."""
    print("\n✏️  Interactive Mode")
    print("   Enter 5 feature values separated by commas.")
    print("   Features: debt_ratio, missed_payments_norm, employment_instability, loan_to_income, credit_age_inv\n")
    print("   Type 'quit' to exit.\n")

    while True:
        raw = input("   Features: ").strip()
        if raw.lower() in ("quit", "exit", "q"):
            print("\n👋 Goodbye!")
            break
        if not raw:
            continue
        try:
            values = [float(x.strip()) for x in raw.split(",")]
            if len(values) != 5:
                print(f"   ⚠️  Please enter exactly 5 values.\n")
                continue
            result = predict(values)
            display(result, values)
        except ValueError:
            print("   ⚠️  Please enter only numbers separated by commas.\n")


if __name__ == "__main__":
    run_demos()
    run_interactive()

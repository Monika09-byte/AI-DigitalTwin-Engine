# -------------------------------
# Human Digital Twin - Full Runner
# -------------------------------

print("\n🧬 Starting Human Digital Twin Experiment...\n")

# ---- RUN MAIN DIGITAL TWIN SIMULATION ----
print("▶ Running Digital Twin Simulation...")
import main

print("✅ Digital Twin simulation completed.\n")

# ---- RUN MODEL EVALUATION ----
print("▶ Running AI Model Evaluation...")
from evaluation.model_evaluation import evaluate_model

evaluate_model()

print("✅ Model evaluation completed.\n")

print("📊 All figures generated inside /results folder.")
print("🎉 Project execution finished successfully!")
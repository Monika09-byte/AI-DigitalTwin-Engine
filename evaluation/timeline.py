from models.predict import predict_risk
from digital_twin.metrics import health_stability_index
import matplotlib.pyplot as plt
import os

# ---------------- PATH SETUP (PROJECT ROOT SAFE) ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULT_DIR, exist_ok=True)


# ---------------- TIMELINE EXPERIMENT ----------------
def run_timeline_experiment(twin, simulator, days=5):

    risks = []
    hsi_scores = []

    for day in range(days):

        # Convert twin state → model input
        model_input = simulator.state_to_model_input(twin.get_state())
        risk = predict_risk(model_input)

        hsi = health_stability_index(
            twin.get_state()["sleep"],
            twin.get_state()["activity"],
            risk
        )

        risks.append(risk)
        hsi_scores.append(hsi)

        # gradual lifestyle improvement
        twin.update_state({
            "sleep": twin.get_state()["sleep"] + 0.5,
            "activity": twin.get_state()["activity"] + 0.5,
            "stress": max(0, twin.get_state()["stress"] - 0.1)
        })

    return risks, hsi_scores


# ---------------- TIMELINE PLOT ----------------
def plot_timeline(risks, hsi_scores):

    days = list(range(len(risks)))

    plt.figure(figsize=(6, 4))
    plt.plot(days, risks, marker='o', label="Disease Risk")
    plt.plot(days, hsi_scores, marker='s', label="Health Stability Index")

    plt.title("Digital Twin Health Evolution Over Time")
    plt.xlabel("Simulation Day")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True)

    # ⭐ SAVE IMAGE (always project/results)
    plt.savefig(
        os.path.join(RESULT_DIR, "fig_timeline.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
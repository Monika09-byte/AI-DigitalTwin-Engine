import matplotlib.pyplot as plt
import os

# ---------------- PATH SETUP (PROJECT ROOT SAFE) ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULT_DIR, exist_ok=True)


# ---------------- RISK COMPARISON ----------------
def plot_risk_comparison(before, after):

    labels = ["Before", "After"]
    values = [before, after]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(labels, values)

    plt.title("Digital Twin Risk Simulation")
    plt.ylabel("Disease Risk Probability")
    plt.ylim(0, 1)

    # show values on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f"{height:.2f}",
            ha='center'
        )

    # ⭐ SAVE IMAGE (always project/results)
    plt.savefig(
        os.path.join(RESULT_DIR, "fig_risk_comparison.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ---------------- TWIN EVOLUTION ----------------
def plot_twin_evolution(history):

    if not history:
        print("No evolution history yet.")
        return

    sleep_values = [state["sleep"] for state in history]

    plt.figure(figsize=(6, 4))
    plt.plot(range(len(sleep_values)), sleep_values, marker='o')

    plt.title("Digital Twin Evolution Over Time")
    plt.xlabel("Update Step")
    plt.ylabel("Sleep Score")
    plt.grid(True)

    # ⭐ SAVE IMAGE
    plt.savefig(
        os.path.join(RESULT_DIR, "fig_twin_evolution.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
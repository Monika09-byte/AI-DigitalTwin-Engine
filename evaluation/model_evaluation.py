import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)
from sklearn.model_selection import train_test_split


# ---------------- PATH SETUP (PROJECT ROOT SAFE) ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULT_DIR, exist_ok=True)


def evaluate_model():

    # ---------------- LOAD DATA ----------------
    data = pd.read_csv("data/heart.csv")

    X = data.drop("target", axis=1)
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---------------- LOAD MODEL ----------------
    model = joblib.load("models/risk_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    X_test_scaled = scaler.transform(X_test)

    # ---------------- PREDICTIONS ----------------
    preds = model.predict(X_test_scaled)
    probs = model.predict_proba(X_test_scaled)[:, 1]

    # ---------------- ACCURACY ----------------
    acc = accuracy_score(y_test, preds)
    print("\nModel Accuracy:", acc)

    # ================= CONFUSION MATRIX =================
    cm = confusion_matrix(y_test, preds)

    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm)
    disp.plot()

    plt.title("Confusion Matrix")

    # ⭐ SAVE IMAGE
    plt.savefig(
        os.path.join(RESULT_DIR, "fig_confusion_matrix.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # ================= ROC CURVE =================
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc_score = roc_auc_score(y_test, probs)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
    plt.plot([0, 1], [0, 1], '--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    # ⭐ SAVE IMAGE
    plt.savefig(
        os.path.join(RESULT_DIR, "fig_roc_curve.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    evaluate_model()
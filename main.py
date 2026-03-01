from evaluation.visualize import plot_risk_comparison, plot_twin_evolution
from models.predict import predict_risk
from simulation.simulator import Simulator
from digital_twin.twin import DigitalTwin
from digital_twin.metrics import health_stability_index

# Initial twin state
initial_health = {
    "age": 52,
    "bp": 130,
    "cholesterol": 230,
    "sleep": 6,
    "activity": 4,
    "stress": 1.5
}

twin = DigitalTwin(initial_health)
sim = Simulator(twin)

# ---------------- BEFORE STATE ----------------
baseline_input = sim.state_to_model_input(twin.get_state())
risk_before = predict_risk(baseline_input)

hsi_before = health_stability_index(
    twin.get_state()["sleep"],
    twin.get_state()["activity"],
    risk_before
)

# ---------------- APPLY LIFESTYLE CHANGE ----------------
twin.update_state({"sleep": 8, "activity": 6})

# ---------------- AFTER STATE ----------------
risk_after = sim.simulate(sleep_change=2, activity_change=2)

hsi_after = health_stability_index(
    twin.get_state()["sleep"],
    twin.get_state()["activity"],
    risk_after
)

# ---------------- OUTPUT ----------------
print("Risk Before:", risk_before)
print("Risk After:", risk_after)

print("Health Stability Index Before:", hsi_before)
print("Health Stability Index After:", hsi_after)

# ---------------- VISUALIZATION ----------------
plot_risk_comparison(risk_before, risk_after)
plot_twin_evolution(twin.show_history())
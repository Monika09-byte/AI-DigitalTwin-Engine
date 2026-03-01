# ai_interface.py

from models.predict import predict_risk
from simulation.simulator import Simulator
from digital_twin.twin import DigitalTwin
from digital_twin.metrics import health_stability_index


def run_digital_twin(user_health_data):
    """
    Main AI entry point for backend integration.

    Input:
        user_health_data (dict)

    Output:
        dict containing risk and health score
    """

    # Create digital twin
    twin = DigitalTwin(user_health_data)
    simulator = Simulator(twin)

    # Current risk
    model_input = simulator.state_to_model_input(twin.get_state())
    risk = predict_risk(model_input)

    # Health Stability Index
    hsi = health_stability_index(
        twin.get_state()["sleep"],
        twin.get_state()["activity"],
        risk
    )

    return {
        "risk_probability": float(risk),
        "health_stability_index": float(hsi)
    }
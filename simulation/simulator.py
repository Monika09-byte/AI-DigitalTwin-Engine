from models.predict import predict_risk
import copy

class Simulator:

    def __init__(self, twin):
        self.twin = twin

    def state_to_model_input(self, state):
        """
        Convert twin health state into ML feature format
        (simplified demo mapping)
        """

        return [
            state.get("age", 52),
            1,
            2,
            state.get("bp", 130),
            state.get("cholesterol", 230),
            0,
            1,
            150,
            0,
            state.get("stress", 1.2),
            2,
            0,
            2
        ]

    def simulate(self, sleep_change=0, activity_change=0):

        simulated_state = copy.deepcopy(self.twin.get_state())

        # lifestyle improvement
        simulated_state["sleep"] += sleep_change
        simulated_state["activity"] += activity_change

        # health improvement logic (simple research assumption)
        simulated_state["bp"] -= activity_change * 2
        simulated_state["stress"] -= sleep_change * 0.2

        model_input = self.state_to_model_input(simulated_state)

        new_risk = predict_risk(model_input)

        return new_risk
import copy

class DigitalTwin:

    def __init__(self, initial_state):
        """
        initial_state: dictionary containing health parameters
        """
        self.state = initial_state
        self.history = []

    def update_state(self, new_data):
        """
        Update health state and store previous snapshot
        """
        self.history.append(copy.deepcopy(self.state))
        self.state.update(new_data)

    def get_state(self):
        """Return current twin state"""
        return self.state

    def show_history(self):
        """Return evolution history"""
        return self.history
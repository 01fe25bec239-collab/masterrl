"""Independent rollout peer for CPU end-to-end tests."""

from copy import deepcopy

from mrl_adapter_trl.rl.peer import score_model


class MockRollout:
    """Copy the trainer weights and probe the independent rollout model."""

    def __init__(self, trainer):
        self.source = trainer.model
        self.model = deepcopy(self.source)
        self.current = ""
        self.source.generate = self.model.generate

    def transfer(self, label):
        self.current = label
        self.model.load_state_dict(self.source.state_dict())

    def label(self):
        return self.current

    def score(self, tokens):
        return score_model(self.model, tokens)

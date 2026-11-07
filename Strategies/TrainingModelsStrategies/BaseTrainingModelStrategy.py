from abc import ABC, abstractmethod


class BaseTrainingModelStrategy(ABC):
    """Abstract Base Class (Strategy) for Phase 2: Model training."""

    @abstractmethod
    def train(self, dataset):
        """Trains a model or a set of models using the provided dataset."""
        pass


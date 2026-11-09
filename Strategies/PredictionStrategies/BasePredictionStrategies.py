from abc import ABC, abstractmethod


class BasePredictionStrategy(ABC):
    """Abstract Base Class (Strategy) for Phase 2: Model training and prediction."""


    @abstractmethod
    def obtain_predictions(self, models , train_data, test_data) :
        """Trains each model in the dictionary and returns a dictionary of predictions."""
        pass


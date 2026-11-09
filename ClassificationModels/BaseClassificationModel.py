import numpy as np
from abc import ABC, abstractmethod


class BaseClassificationModel(ABC):
    """
    Abstract base class defining a standard interface
    for all classification models.
    """

    @abstractmethod
    def __init__(self, **kwargs):
        """Every classifier must initialize its hyperparameters."""
        super().__init__()

    @abstractmethod
    def fit(self, training_predictors, training_labels):
        """
        Method to train the model by storing
        or processing the training data.
        """
        pass

    @abstractmethod
    def predict(self, test_predictors):
        """
        Method to perform predictions on test data
        returning the estimated labels.
        """
        pass
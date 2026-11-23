from abc import ABC, abstractmethod


class BaseDatasetLoaderStrategy(ABC):
    """
    Abstract Base Class for loading raw datasets and splitting them
    into predictors (X) and labels (y).
    """

    @abstractmethod
    def load_data(self) -> dict:
        """
        Loads raw data and returns features and labels.

        Returns:
            tuple: (X, y) where X are the predictors and y are the labels.
        """
        pass
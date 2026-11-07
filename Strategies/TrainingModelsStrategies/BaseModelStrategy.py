from abc import ABC, abstractmethod
from sklearn.cluster import KMeans
from Models.KNearestNeighbours import KNearestNeighbors

class BaseTrainingModelStrategy(ABC):
    """Abstract Base Class (Strategy) for Phase 2: Model training."""

    @abstractmethod
    def train(self, dataset):
        """Trains a model or a set of models using the provided dataset."""
        pass


class KMeansTrainingStrategy(BaseTrainingModelStrategy):
    """Concrete Strategy: trains a KMeans model using the dataset predictors."""

    def __init__(self, n_clusters=8, random_state=42):
        pass
    def train(self, dataset, k_values):
        models = {}

        for k in k_values:
            for key_dataSet, value in dataset.items():
                model_dataset = key_dataSet
                model_name = f"KNN (k={k})"

                if model_dataset not in models:
                    models[model_dataset] = {}

                modelk = KNearestNeighbors(k=k)
                modelk.fit(training_predictors=dataset[key_dataSet]["predictors"], training_labels=dataset[key_dataSet]["targets"])

                models[model_dataset][model_name] = modelk

        return models

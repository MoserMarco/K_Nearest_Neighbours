
from ClassificationModels.ClassificationModels import KNearestNeighbors
from Strategies.TrainingModelsStrategies.BaseTrainingModelStrategy import BaseTrainingModelStrategy



class KNearestNeighboursTrainingStrategy(BaseTrainingModelStrategy):
    """Concrete Strategy: trains a KMeans model using the dataset predictors."""

    def __init__(self, k_values = 3):
        self.k_values = k_values
        pass
    def train(self, dataset):
        models = {}

        for k in self.k_values:
            for key_dataSet, value in dataset.items():
                model_dataset = key_dataSet
                model_name = f"KNN (k={k})"

                if model_dataset not in models:
                    models[model_dataset] = {}

                modelk = KNearestNeighbors(k=k)
                modelk.fit(training_predictors=dataset[key_dataSet]["predictors"], training_labels=dataset[key_dataSet]["targets"])

                models[model_dataset][model_name] = modelk

        return models
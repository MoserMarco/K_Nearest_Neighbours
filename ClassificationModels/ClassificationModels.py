import numpy as np
from ClassificationModels.BaseClassificationModel import BaseClassificationModel

class KNearestNeighbors(BaseClassificationModel):

    def __init__(self, k=5):
        self.K_neighbors = k
        self.training_predictors = None
        self.training_labels = None

    def fit(self, training_predictors, training_labels):

        self.training_predictors = np.array(training_predictors)
        self.training_labels = np.array(training_labels)

    def calculateDistance(self, test_predictors):

        train_sq = np.sum(self.training_predictors ** 2, axis=1)

        test_sq = np.sum(test_predictors ** 2, axis=1, keepdims=True)

        cross_term = np.dot(test_predictors, self.training_predictors.T)

        distances_sq = test_sq + train_sq - 2 * cross_term
        distances_sq = np.maximum(distances_sq, 0)

        return np.sqrt(distances_sq)

    def predict(self, test_predictors):
        if test_predictors.ndim == 1:
            test_predictors = test_predictors.reshape(1, -1)

        distances = self.calculateDistance(test_predictors)

        k_indices = np.argsort(distances, axis=1)[:, :self.K_neighbors]

        k_nearest_labels = self.training_labels[k_indices]

        predictions = []
        for row in k_nearest_labels:
            most_common = np.bincount(row).argmax()
            predictions.append(most_common)

        return np.array(predictions)

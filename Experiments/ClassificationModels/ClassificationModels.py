import numpy as np
from Experiments.ClassificationModels.BaseClassificationModel import BaseClassificationModel
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

class KNearestNeighbors(BaseClassificationModel):
    """k-Nearest Neighbors classifier using vectorized Euclidean distances."""

    def __init__(self, k=5):
        # Number of nearest neighbors considered during voting
        self.K_neighbors = k
        # Training features and labels stored lazily during fit() (lazy learner)
        self.training_predictors = None
        self.training_labels = None

    def fit(self, training_predictors, training_labels):
        # Store training data as NumPy arrays without explicit model training
        self.training_predictors = np.array(training_predictors)
        self.training_labels = np.array(training_labels)

    def calculateDistance(self, test_predictors):
        # Compute pairwise Euclidean distances via ||x - y||^2 = ||x||^2 + ||y||^2 - 2(x . y)
        # Sum of squared features for each training sample -> shape (n_train,)
        train_sq = np.sum(self.training_predictors ** 2, axis=1)

        # Sum of squared features for each test sample -> shape (n_test, 1) for broadcasting
        test_sq = np.sum(test_predictors ** 2, axis=1, keepdims=True)

        # Dot product between test and training samples -> shape (n_test, n_train)
        cross_term = np.dot(test_predictors, self.training_predictors.T)

        # Combine terms and clamp to >= 0 to avoid negative values from floating-point rounding
        distances_sq = test_sq + train_sq - 2 * cross_term
        distances_sq = np.maximum(distances_sq, 0)

        return np.sqrt(distances_sq)

    def predict(self, test_predictors):
        # Ensure a single sample is treated as a 2D row vector (1, n_features)
        if test_predictors.ndim == 1:
            test_predictors = test_predictors.reshape(1, -1)

        # Compute distances from each test sample to all training samples
        distances = self.calculateDistance(test_predictors)

        # Sort neighbor indices by distance (ascending) and keep the first K neighbors
        k_indices = np.argsort(distances, axis=1)[:, :self.K_neighbors]

        # Map neighbor indices to their corresponding class labels
        k_nearest_labels = self.training_labels[k_indices]

        # Majority vote across the K nearest neighbors for each test sample
        predictions = []
        for row in k_nearest_labels:
            most_common = np.bincount(row).argmax()
            predictions.append(most_common)

        return np.array(predictions)

class MultinomialLogisticRegression(BaseClassificationModel):
    """
    Concrete implementation of a Multinomial Logistic Regression classifier
    following the BaseClassificationModel interface.
    """

    def __init__(self, **kwargs):
        """
        Initializes the Multinomial Logistic Regression model.
        Accepts standard scikit-learn LogisticRegression hyperparameters via **kwargs,
        setting sensible defaults for multi-class classification (like MNIST).
        """
        super().__init__()

        # Set default parameters for multinomial classification and a suitable solver
        # Any custom parameters passed via kwargs will override these defaults.
        default_params = {

            "solver": "lbfgs",
            "max_iter": 1000,  # Increased to ensure convergence on complex datasets like MNIST
            "random_state": 42
        }
        default_params.update(kwargs)

        self.model = LogisticRegression(**default_params)

    def fit(self, training_predictors, training_labels):
        """
        Trains the multinomial logistic regression model using the provided predictors and labels.
        """
        self.model.fit(training_predictors, training_labels)


    def predict(self, test_predictors):
        """
        Performs predictions on test data returning the estimated labels.
        """
        return self.model.predict(test_predictors)

class SupportVectorMachineClassifier(BaseClassificationModel):
    """
    Concrete implementation of a Support Vector Machine (SVM) classifier
    following the BaseClassificationModel interface.
    """

    def __init__(self, **kwargs):
        """
        Initializes the SVM classifier model.
        Accepts standard scikit-learn SVC hyperparameters via **kwargs,
        setting sensible defaults for multi-class and general classification tasks.
        """
        super().__init__()

        # Set default parameters for the SVM classifier (e.g., RBF kernel, C=1.0)
        # Any custom parameters passed via kwargs will override these defaults.
        default_params = {
            "kernel": "rbf",  # 'linear', 'poly', 'rbf', 'sigmoid', etc.
            "C": 1.0,  # Regularization parameter
            "gamma": "scale",  # Kernel coefficient for 'rbf', 'poly' and 'sigmoid'
            "random_state": 42
        }
        default_params.update(kwargs)

        self.model = SVC(**default_params)

    def fit(self, training_predictors, training_labels):
        """
        Trains the SVM classifier model using the provided predictors and labels.
        """
        self.model.fit(training_predictors, training_labels)
        return self

    def predict(self, test_predictors):
        """
        Performs predictions on test data returning the estimated labels.
        """
        return self.model.predict(test_predictors)


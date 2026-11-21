from Strategies.DatasetLoaderStrategies.BaseDatasetLoaderStrategy import BaseDatasetLoaderStrategy
import numpy as np
from sklearn.datasets import fetch_openml

class MNISTDatasetLoader(BaseDatasetLoaderStrategy):

    def load_data(self) -> dict:
        mnist = fetch_openml(
            "mnist_784", version=1, parser="liac-arff", as_frame=False
        )

        # Normalize pixels by dividing by 255.0 to optimize KNN performance
        X = np.array(mnist.data) / 255.0
        y = np.array(mnist.target, dtype=int)

        return {
            "mnist": {
                "predictors": X,
                "targets": y
            }
        }


class NoisyMNISTDatasetLoader(BaseDatasetLoaderStrategy):
    def __init__(
        self,
        feature_noise_std: float = 0.25,
        label_noise_rate: float = 0.15,
        random_state: int = 42,
    ):
        self.feature_noise_std = feature_noise_std
        self.label_noise_rate = label_noise_rate
        self.random_state = random_state

    def load_data(self) -> dict:
        rng = np.random.default_rng(self.random_state)

        mnist = fetch_openml(
            "mnist_784", version=1, parser="liac-arff", as_frame=False
        )

        # Normalizzazione dei pixel come nello script originale
        X = np.array(mnist.data, dtype=np.float64) / 255.0
        y = np.array(mnist.target, dtype=int)

        # 1. Rumore gaussiano sui pixel (clippato in [0.0, 1.0] per restare nel range valido)
        if self.feature_noise_std > 0:
            X = X + rng.normal(loc=0.0, scale=self.feature_noise_std, size=X.shape)
            X = np.clip(X, 0.0, 1.0)

        # 2. Label noise: una frazione delle etichette viene sostituita con un'altra classe
        if self.label_noise_rate > 0:
            n_samples = len(y)
            n_noisy = int(self.label_noise_rate * n_samples)
            noisy_indices = rng.choice(n_samples, size=n_noisy, replace=False)

            unique_classes = np.unique(y)
            for idx in noisy_indices:
                other_classes = unique_classes[unique_classes != y[idx]]
                y[idx] = rng.choice(other_classes)

        return {
            "mnist_noisy": {
                "predictors": X,
                "targets": y,
            }
        }
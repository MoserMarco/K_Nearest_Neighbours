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
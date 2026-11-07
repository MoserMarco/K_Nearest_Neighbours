
import numpy as np
from Data.MNISTDataset import (MNISTDataset)
from Strategies.DatasetStrategies.BaseDatasetStrategy import (
    BaseDatasetStrategy,
)
from sklearn.model_selection import train_test_split


class SingleSplitDatasetStrategy(BaseDatasetStrategy):
  """Concrete Strategy: loads full MNIST and creates a single Train/Test split."""

  def __init__(self, test_size=0.2, sample_limit=None):
    self.test_size = test_size
    self.sample_limit = sample_limit

  def prepare_data(self):
    print("Executing Single Split Dataset Strategy...")
    full_dataset = MNISTDataset.load_from_openml()

    if self.sample_limit:
      full_dataset = full_dataset.get_subset(0,self.sample_limit)

    X_train, X_test, y_train, y_test = train_test_split(
        full_dataset.X, full_dataset.y, test_size=self.test_size, random_state=42
    )


    return {
        "train": {"train1": {"predictors": X_train, "targets": y_train}},
        "test": {"test1": { "predictors": X_test, "targets": y_test }},
    }
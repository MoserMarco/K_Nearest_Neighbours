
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

    key_name = f"{self.sample_limit}_test_{self.test_size}"
    return {
        "train": {"key_name": {"predictors": X_train, "targets": y_train}},
        "test": {"key_name": { "predictors": X_test, "targets": y_test }},
    }

class MultiSplitDatasetStrategy(BaseDatasetStrategy):
      """Concrete Strategy: loads full MNIST and creates multiple Train/Test splits

      across different sample limits and test sizes.
      """

      def __init__(self, sample_limits=None, test_sizes=None):
          self.sample_limits = (
              sample_limits if isinstance(sample_limits, list) else [sample_limits]
          )
          self.test_sizes = (
              test_sizes if isinstance(test_sizes, list) else [test_sizes]
          )

      def prepare_data(self):
          print("Executing Multi Split Dataset Strategy...")
          full_dataset = MNISTDataset.load_from_openml()

          train_dict = {}
          test_dict = {}


          for limit in self.sample_limits:

              if limit:
                  subset = full_dataset.get_subset(0, limit)
                  label_limit = f"size_{limit}"
              else:
                  subset = full_dataset
                  label_limit = f"size_full"

              for test_size in self.test_sizes:
                  key_name = f"{label_limit}_test_{test_size}"

                  X_train, X_test, y_train, y_test = train_test_split(
                      subset.X, subset.y, test_size=test_size, random_state=42
                  )

                  train_dict[key_name] = {"predictors": X_train, "targets": y_train}
                  test_dict[key_name] = {"predictors": X_test, "targets": y_test}

          return {
              "train": train_dict,
              "test": test_dict,
          }

import numpy as np
from sklearn.datasets import fetch_openml

from Data.MNISTDataPoint import MNISTDataPoint


class MNISTDataset:
  """Manages the full MNIST-784 dataset, supporting slicing,

  subsampling, and fast data retrieval for experiments.
  """

  def __init__(self, X, y):
    self.X = np.array(X)
    self.y = np.array(y, dtype=int)

  @classmethod
  def load_from_openml(cls):
    print("Loading MNIST-784 dataset from OpenML...")
    mnist = fetch_openml(
        "mnist_784", version=1, parser="liac-arff", as_frame=False
    )

    # Normalize pixels by dividing by 255.0 to optimize KNN performance
    X = np.array(mnist.data) / 255.0
    Y = np.array(mnist.target, dtype=int)

    #print(f"Dataset successfully loaded! Total samples: {len(X)}, Features: {X.shape[1]}")
    return cls(X, Y)

  def __len__(self):
    return len(self.X)

  def __getitem__(self, idx):
    """Allows accessing a single data point (e.g., dataset[0])

    or slicing (e.g., dataset[:1000]).
    """
    if isinstance(idx, slice):
      return MNISTDataset(self.X[idx], self.y[idx])
    return MNISTDataPoint(
        image_vector=self.X[idx], true_label=self.y[idx], index=idx
    )

  def get_subset(self,firstElement, size):
    """Returns a new MNISTDataset sliced to the specified size."""
    if firstElement + size > len(self.X):
      size = len(self.X) - firstElement
    return MNISTDataset(self.X[firstElement:firstElement + size], self.y[firstElement:firstElement+size])
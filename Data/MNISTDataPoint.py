import numpy as np


class MNISTDataPoint:
  """Represents a single data point (an MNIST image, true label, and prediction)."""

  def __init__(self, image_vector, true_label, pred_label=None, index=None):
    # Normalized pixel vector (values between 0 and 1)
    self.image_vector = np.array(image_vector, dtype=float)
    self.true_label = int(true_label)
    self.pred_label = int(pred_label) if pred_label is not None else None
    self.index = index

  def get_28x28_image(self):
    """Reshapes and returns the image vector into a 28x28 matrix for plotting."""
    return self.image_vector.reshape(28, 28)

  def is_correct(self):
    if self.pred_label is None:
      return None
    return self.true_label == self.pred_label

  def __repr__(self):
    return (
        f"MNISTDataPoint(index={self.index}, true={self.true_label},"
        f" pred={self.pred_label})"
    )
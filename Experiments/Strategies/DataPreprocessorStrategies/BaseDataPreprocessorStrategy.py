from abc import ABC, abstractmethod


class BaseDataPreprocessorStrategy(ABC):
  """Abstract Strategy interface for Phase 1: Dataset loading and preparation."""

  @abstractmethod
  def prepocess_data(self, full_dataset):
    """Returns training and testing data structures."""
    pass
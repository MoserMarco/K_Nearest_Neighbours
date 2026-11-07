from abc import ABC, abstractmethod


class BaseDatasetStrategy(ABC):
  """Abstract Strategy interface for Phase 1: Dataset loading and preparation."""

  @abstractmethod
  def prepare_data(self):
    """Returns training and testing data structures."""
    pass
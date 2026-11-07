from abc import ABC, abstractmethod



class BaseEvaluationStrategy(ABC):
  """Abstract Strategy interface for Phase 4: Metric evaluation."""

  @abstractmethod
  def compute( self, test_datasets, predictions):
    """Computes a specific performance metric."""
    pass
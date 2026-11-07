from abc import ABC, abstractmethod



class BaseEvaluationStrategy(ABC):
  """Abstract Strategy interface for Phase 4: Metric evaluation."""

  @abstractmethod
  def compute( y_true, y_pred):
    """Computes a specific performance metric."""
    pass
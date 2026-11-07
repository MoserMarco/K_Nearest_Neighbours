
from abc import ABC, abstractmethod

class BaseIndependentVariableStrategy(ABC):
  """Abstract Base Class (Strategy) for defining and generating

  independent variable values (X-axis) for experiments.
  """

  @abstractmethod
  def get_x_values(self, x_values):
    """Returns the sequence or collection of X-axis values."""
    pass
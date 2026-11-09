
from abc import ABC, abstractmethod

class BaseIndependentVariableStrategy(ABC):
  """Abstract Base Class (Strategy) for defining and generating

  independent variable values (X-axis) for experiments.
  """
  def __init__(self, x_values):
    self.x_values = x_values

  @abstractmethod
  def get_x_values(self):

    pass
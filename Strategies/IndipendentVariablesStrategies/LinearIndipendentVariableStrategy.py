
from Strategies.IndipendentVariablesStrategies.BaseIndependentVariableStrategy import BaseIndependentVariableStrategy

class LinearIndipendentVariableStrategy(BaseIndependentVariableStrategy):
  """Concrete Strategy: takes a predefined list/iterable of X values

  and returns it directly as a list.
  """



  def get_x_values(self, x_values):
    """Returns the stored list of X values."""
    return x_values
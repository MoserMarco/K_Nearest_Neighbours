from Strategies.PlotStrategies.BasePlotStrategy import BasePlotStrategy
import matplotlib.pyplot as plt
class LinePlotStrategy(BasePlotStrategy):
  """Concrete Strategy: renders line charts."""

  def _render_charts(self,  x_data, y_dict):

    for label, y_values in y_dict.items():
      plt.plot(
          x_data, y_values, marker="o", linewidth=2, linestyle="-", label=self.legend[:len(y_dict)]
      )

    if len(y_dict) > 0:
        plt.legend(loc="best", frameon=True)
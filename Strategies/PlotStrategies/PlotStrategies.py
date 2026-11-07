from Strategies.PlotStrategies.BasePlotStrategy import BasePlotStrategy
import matplotlib.pyplot as plt



class LinePlotStrategy(BasePlotStrategy):
  """Concrete Strategy: renders line charts."""

  def _render_charts(self, x_data, y_dict):
      for i, (label_key, y_values) in enumerate(y_dict.items()):

          current_label = (
              self.legend[i]
              if self.legend and i < len(self.legend)
              else label_key
          )

          plt.plot(
              x_data,
              y_values,
              marker="o",
              linewidth=2,
              linestyle="-",
              label=current_label,
          )

      if len(y_dict) > 0:
          plt.legend(loc="best", frameon=True)
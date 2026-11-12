from Strategies.PlotStrategies.BasePlotStrategy import BasePlotStrategy
import matplotlib.pyplot as plt
import numpy as np


class LinePlotStrategy(BasePlotStrategy):
  """Concrete Strategy: renders line charts."""

  def _render_charts(self, x_data, y_dict,x_axis="parameter" ):
      y_dict = super().transform_dict_for_plotting(y_dict = y_dict,x_axis = x_axis)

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




class BarPlotStrategy(BasePlotStrategy):


    def _render_charts(self, x_data, y_dict):
        y_dict = super().transform_dict_for_plotting(models_dict = y_dict)
        x = np.arange(len(x_data))
        num_series = len(y_dict)


        total_width = 0.8
        bar_width = total_width / num_series

        for i, (label_key, y_values) in enumerate(y_dict.items()):
            current_label = (
                self.legend[i]
                if self.legend and i < len(self.legend)
                else label_key
            )


            offset = (i - num_series / 2 + 0.5) * bar_width

            plt.bar(
                x + offset,
                y_values,
                width=bar_width,
                label=current_label,
            )


        plt.xticks(x, x_data)

        if num_series > 0:
            plt.legend(loc="best", frameon=True)
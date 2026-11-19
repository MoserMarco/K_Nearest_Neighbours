from Analysis.PlotStrategies.BasePlotStrategy import BasePlotStrategy
import matplotlib.pyplot as plt
import numpy as np


class LinePlotStrategy(BasePlotStrategy):

    def _render_charts(self, x_data, y_dict, x_axis):

        grouped_lines = {}

        for (x_val, line_name), y_values in y_dict.items():
            if line_name not in grouped_lines:
                grouped_lines[line_name] = {}

            val = sum(y_values) / len(y_values) if isinstance(y_values, list) and len(y_values) > 0 else y_values
            grouped_lines[line_name][x_val] = val

        # Mantiene l'ordine originale di x_data (o rimuove i duplicati preservando l'ordine)
        ordered_x = list(dict.fromkeys(x_data))

        for i, (line_name, x_y_map) in enumerate(grouped_lines.items()):
            current_y_values = [x_y_map.get(x, None) for x in ordered_x]

            current_label = (
                self.legend[i]
                if self.legend and i < len(self.legend)
                else str(line_name)
            )

            plt.plot(
                x_axis,
                current_y_values,
                marker="o",
                linewidth=2,
                linestyle="-",
                label=current_label,
            )

        if len(grouped_lines) > 0:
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
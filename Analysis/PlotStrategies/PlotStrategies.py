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


        ordered_x = list(dict.fromkeys(x_data))


        positions = list(range(len(x_axis)))

        for i, (line_name, x_y_map) in enumerate(grouped_lines.items()):
            current_y_values = [x_y_map.get(x, None) for x in ordered_x]

            current_label = (
                self.legend[i]
                if self.legend and i < len(self.legend)
                else str(line_name)
            )

            plt.plot(
                positions,
                current_y_values,
                marker="o",
                linewidth=2,
                linestyle="-",
                label=current_label,
            )


        plt.xticks(positions, x_axis)

        if len(grouped_lines) > 0:
            plt.legend(loc="best", frameon=True)

class BarPlotStrategy(BasePlotStrategy):

    def _render_charts(self, x_data, y_dict, x_axis):

        grouped_bars = {}

        for (x_val, bar_name), y_values in y_dict.items():
            if bar_name not in grouped_bars:
                grouped_bars[bar_name] = {}

            val = (
                sum(y_values) / len(y_values)
                if isinstance(y_values, list) and len(y_values) > 0
                else y_values
            )
            grouped_bars[bar_name][x_val] = val


        ordered_x = list(dict.fromkeys(x_data))


        positions = list(range(len(x_axis)))

        num_groups = len(grouped_bars)
        total_width = 0.8
        bar_width = total_width / num_groups if num_groups > 0 else total_width

        for i, (bar_name, x_y_map) in enumerate(grouped_bars.items()):

            current_y_values = [
                x_y_map.get(x) if x_y_map.get(x) is not None else 0
                for x in ordered_x
            ]

            current_label = (
                self.legend[i]
                if self.legend and i < len(self.legend)
                else str(bar_name)
            )


            offset = (i - (num_groups - 1) / 2) * bar_width
            bar_positions = [pos + offset for pos in positions]

            plt.bar(
                bar_positions,
                current_y_values,
                width=bar_width,
                label=current_label,
            )


        plt.xticks(positions, x_axis)

        if len(grouped_bars) > 0:
            plt.legend(loc="best", frameon=True)
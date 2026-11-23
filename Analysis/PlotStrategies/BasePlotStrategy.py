from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
from pathlib import Path


class BasePlotStrategy(ABC):
    """Abstract Base Class for plotting implementing a Template Method."""

    def __init__(
        self,
        title="Experiment Name",
        xlabel="Axis X Label",
        ylabel="Axis Y Label",
        legend=None,
        output_dir=None,
        filename="plot",
    ):
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.legend = legend if legend is not None else [f"Legend Label {i}" for i in range(1, 11)]
        self.output_dir = output_dir
        self.filename = filename

    def plot(self, x_data, y_dict: dict, x_axis):
        plt.figure(figsize=(9, 5))

        self._render_charts(x_data, y_dict, x_axis)

        plt.title(self.title, fontsize=12, fontweight="bold")
        plt.xlabel(self.xlabel, fontsize=10)
        plt.ylabel(self.ylabel, fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.6)

        plt.tight_layout()

        folder = Path(self.output_dir)
        folder.mkdir(parents=True, exist_ok=True)

        file_path = folder / self.filename
        if file_path.suffix.lower() != ".png":
            file_path = file_path.with_suffix(".png")

        plt.savefig(file_path, dpi=300)
        plt.close()


    @abstractmethod
    def _render_charts(self, plt,  x_data, y_dict):
        """Hook method: implemented by subclasses to draw specific chart elements

        (e.g., plt.plot vs plt.bar).
        """
        pass
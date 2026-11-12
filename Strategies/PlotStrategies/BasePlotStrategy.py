from abc import ABC, abstractmethod
import matplotlib.pyplot as plt



class BasePlotStrategy(ABC):
  """Abstract Base Class for plotting implementing a Template Method.

  Centralizes all common layout configurations (title, labels, grid, legend, show)
  so subclasses only need to implement the specific chart rendering logic.
  """

  def __init__(
          self,
          title="Experiment Name",
          xlabel="Axis X Label",
          ylabel="Axis Y Label",
          legend=["Legend Label 1", "Legend Label 2", "Legend Label 3", "Legend Label 4", "Legend Label 5","Legend Label 6", "Legend Label 7", "Legend Label 8", "Legend Label 9", "Legend Label 10"],
  ):
      self.title = title
      self.xlabel = xlabel
      self.ylabel = ylabel
      self.legend = legend

  def plot(
      self,
      x_data,
      y_dict: dict,

  ):

    """Template Method: manages the standard plotting lifecycle and layout."""
    plt.figure(figsize=(9, 5))

    # 1. Delegate the specific chart drawing (lines, bars, etc.) to the subclass

    self._render_charts( x_data, y_dict)

    # 2. Apply shared common layout configurations (never repeated!)
    plt.title(self.title, fontsize=12, fontweight="bold")
    plt.xlabel(self.xlabel, fontsize=10)
    plt.ylabel(self.ylabel, fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)



    plt.tight_layout()
    plt.show()

  def transform_dict_for_plotting(self, y_dict: dict, x_axis="parameter"):
    """
    Converts a dictionary with tuple keys (dataset, model_name) into the
    nested format expected by the plotting strategy, allowing axis inversion.

    Args:
        models_dict: Dictionary with keys like (dataset_name, "KNN (K=5)")
        x_axis: "parameter" (default) -> X-axis = parameter value (e.g., k or C), Lines = Dataset
                "dataset"             -> X-axis = Dataset, Lines = Parameter values
    """
    transformed = {}


    for (dataset_name, model_name), results in y_dict.items():

      #primary_key = dataset_name if x_axis == "parameter" else model_name
      primary_key = model_name

      if primary_key not in transformed:
        transformed[primary_key] = []


      transformed[primary_key].append(results)


    return transformed

  @abstractmethod
  def _render_charts(self, plt,  x_data, y_dict):
    """Hook method: implemented by subclasses to draw specific chart elements

    (e.g., plt.plot vs plt.bar).
    """
    pass
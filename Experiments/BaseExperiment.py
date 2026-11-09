from abc import ABC, abstractmethod


class BaseExperiment(ABC):
  """Abstract class implementing an enhanced Template Method Pattern

  for ML experiments, supporting 5 logical phases and state management.
  """

  def __init__(self, **kwargs):
    self.dataset_strategy = None
    self.trainModels_strategy = None
    self.prediction_strategy = None
    self.indipendentVariable_strategy = None
    self.evaluation_strategies = None
    self.plot_strategy = None

    # State management
    self.datasetsTraining = {}
    self.datasetsTesting = {}
    self.models = {}
    self.predictions = {}
    self.x_values = None
    self.y_values = {}


    self.setStrategies(**kwargs)


  @abstractmethod
  def setStrategies(self, dataset_strategy=None, trainModels_strategy=None, prediction_strategy=None,
                  indipendentVariable_strategy=None, evaluation_strategies=None, plot_strategy=None):
    pass





  def run(self):

    print("--- [PHASE 1] Setup Strategies ---")


    print("--- [PHASE 2] Setup Dataset(s) ---")
    dataset = self.dataset_strategy.prepare_data()
    self.datasetsTraining = dataset["train"]
    self.datasetsTesting = dataset["test"]

    print("--- [PHASE 3] Setup Model(s) ---")
    self.models = self.trainModels_strategy.train(dataset = self.datasetsTraining)

    print("--- [PHASE 4]  Get Predictions ---")
    self.predictions = self.prediction_strategy.obtain_predictions(self.models, self.datasetsTesting)

    print("--- [PHASE 5] Define X-axis Values ---")
    self.x_values = self.indipendentVariable_strategy.get_x_values()

    print("--- [PHASE 6] Evaluate Y-axis Values  ---")
    self.y_values = self.evaluation_strategies.compute( self.datasetsTesting,self.predictions)

    print("--- [PHASE 7] Plot Results ---")
    self.plot_strategy.plot(self.x_values,self.y_values)
    print("\nExperiment completed successfully!")







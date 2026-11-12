from abc import ABC, abstractmethod
from pathlib import Path


class BaseExperiment(ABC):
  """Abstract class implementing an enhanced Template Method Pattern

  for ML experiments, supporting 5 logical phases and state management.
  """

  def __init__(self, experimentName):
    self.dataset_strategy = None
    self.trainModels_strategy = None
    self.prediction_strategy = None
    self.evaluation_strategies = None
    self.save_startegy = None

    self.experimentName = f"Results/{experimentName}"


    # State management
    self.datasetsTraining = {}
    self.datasetsTesting = {}
    self.models = {}
    self.predictions = {}
    self.metrics_values = {}

    self.setStrategies()





  @abstractmethod
  def setStrategies(self,
                    dataset_strategy=None,
                    trainModels_strategy=None,
                    prediction_strategy=None,
                    evaluation_strategies=None,
                    save_startegy=None):
    pass





  def run(self):

    print("--- [PHASE 1] Setup Strategies and Results File ---")


    if Path(self.experimentName).exists():
      Path(self.experimentName).unlink()

    print("--- [PHASE 2] Setup Dataset(s) ---")
    dataset = self.dataset_strategy.prepare_data()
    self.datasetsTraining = dataset["train"]
    self.datasetsTesting = dataset["test"]

    print("--- [PHASE 3] Setup Model(s) ---")
    self.models = self.trainModels_strategy.train(dataset = self.datasetsTraining)

    print("--- [PHASE 4]  Get Predictions ---")
    self.predictions = self.prediction_strategy.obtain_predictions(self.models, self.datasetsTesting)

    print("--- [PHASE 5] Evaluate Metrics Values  ---")
    self.metrics_values = self.evaluation_strategies.compute( self.datasetsTesting,self.predictions)

    print("--- [PHASE 6] Save Results of the Experiments  ---")
    self.save_startegy.save(self.metrics_values)


    print("\nExperiment completed successfully!")







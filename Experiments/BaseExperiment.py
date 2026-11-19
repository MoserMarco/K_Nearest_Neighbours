from abc import ABC, abstractmethod
from pathlib import Path


class BaseExperiment(ABC):
    """Abstract class implementing an enhanced Template Method Pattern

    for ML experiments, supporting 5 logical phases and state management.
    """

    def __init__(self, experimentName, numberOfExperiments):
        # self.dataset_strategy = None
        self.datsetLoader_strategy = None
        self.datsetPreprocessor_strategy = None

        self.trainModels_strategy = None
        self.prediction_strategy = None
        self.evaluation_strategies = None
        self.save_startegy = None

        self.experimentName = f"Results/RawResults/{experimentName}"
        self.numberOfExperiements = numberOfExperiments

        # State management
        self.datasetsTraining = {}
        self.datasetsTesting = {}
        self.models = {}
        self.predictions = {}
        self.metrics_values = {}

        self.setStrategies()

    @abstractmethod
    def setStrategies(self,
                      datsetLoader_strategy=None,
                      datsetPreprocessor_strategy=None,
                      trainModels_strategy=None,
                      prediction_strategy=None,
                      evaluation_strategies=None,
                      save_startegy=None):
        pass

    def run(self):
        print("=" * 65)
        print(f"PIPELINE START: {self.experimentName.split('/')[-1].split('.')[0]} (Total Experiments: {self.numberOfExperiements})")
        print("=" * 65)
        print("[SETUP 1/2] Cleaning previous results file...")

        if Path(self.experimentName).exists():
            Path(self.experimentName).unlink()

        print("[SETUP 2/2] Loading dataset(s)...")
        fullDatasets = self.datsetLoader_strategy.load_data()

        for i in range(self.numberOfExperiements):
            exp_tag = f"[Exp {i + 1}/{self.numberOfExperiements}]"
            print("\n" + "-" * 65)
            print(f"STARTING EXPERIMENT {i + 1} OF {self.numberOfExperiements}")
            print("-" * 65)

            print(f"{exp_tag} [Phase 1/5] Preprocessing dataset(s)...")
            dataset = self.datsetPreprocessor_strategy.prepocess_data(datasets=fullDatasets)
            self.datasetsTraining = dataset["train"]
            self.datasetsTesting = dataset["test"]

            print(f"{exp_tag} [Phase 2/5] Training model(s)...")
            self.models = self.trainModels_strategy.train(dataset=self.datasetsTraining)

            print(f"{exp_tag} [Phase 3/5] Generating predictions...")
            self.predictions = self.prediction_strategy.obtain_predictions(self.models, self.datasetsTesting)

            print(f"{exp_tag} [Phase 4/5] Evaluating metrics...")
            self.metrics_values = self.evaluation_strategies.compute(self.datasetsTesting, self.predictions)

            print(f"{exp_tag} [Phase 5/5] Saving results...")
            self.save_startegy.save(self.metrics_values)

        print("\n" + "=" * 65)
        print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
        print("=" * 65)

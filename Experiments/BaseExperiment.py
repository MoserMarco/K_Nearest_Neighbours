from abc import ABC, abstractmethod
from pathlib import Path


class BaseExperiment(ABC):
    """Abstract class implementing an enhanced Template Method Pattern

    for ML experiments, supporting 5 logical phases and state management.
    """

    def __init__(self, experimentName, numberOfExperiments):

        self.datasetLoader_strategy = None
        self.datasetPreprocessor_strategy = None
        self.trainModels_strategy = None
        self.prediction_strategy = None
        self.evaluation_strategies = None
        self.save_strategy = None


        self.setExperimentName(experimentName)
        self.numberOfExperiments = numberOfExperiments





        # State management
        self.datasetsTraining = {}
        self.datasetsTesting = {}
        self.models = {}
        self.predictions = {}
        self.metrics_values = {}

        self.setStrategies()

    @abstractmethod
    def setStrategies(self,
                      datasetLoader_strategy=None,
                      datasetPreprocessor_strategy=None,
                      trainModels_strategy=None,
                      prediction_strategy=None,
                      evaluation_strategies=None,
                      save_strategy=None):
        pass

    def setExperimentName(self, experimentName):
        project_root = Path(__file__).resolve().parents[1]
        self.experimentName = str(project_root / "Results" / "RawResults" / experimentName)

    def setNumberOfExperiments(self, numberOfExperiments):
        self.numberOfExperiments = numberOfExperiments


    def run(self):
        print("=" * 65)
        print(f"PIPELINE START: {self.experimentName.split('/')[-1]} (Total Experiments: {self.numberOfExperiments})")
        print("=" * 65)
        print("[SETUP 1/2] Cleaning previous results file...")

        if Path(self.experimentName).exists():
            Path(self.experimentName).unlink()

        print("[SETUP 2/2] Loading dataset(s)...")
        fullDatasets = self.datasetLoader_strategy.load_data()

        for i in range(self.numberOfExperiments):
            exp_tag = f"[Exp {i + 1}/{self.numberOfExperiments}]"
            print("\n" + "-" * 65)
            print(f"STARTING EXPERIMENT {i + 1} OF {self.numberOfExperiments}")
            print("-" * 65)

            print(f"{exp_tag} [Phase 1/5] Preprocessing dataset(s)...")
            dataset = self.datasetPreprocessor_strategy.prepocess_data(datasets=fullDatasets)
            self.datasetsTraining = dataset["train"]
            self.datasetsTesting = dataset["test"]

            print(f"{exp_tag} [Phase 2/5] Training model(s)...")
            self.models = self.trainModels_strategy.train(dataset=self.datasetsTraining)

            print(f"{exp_tag} [Phase 3/5] Generating predictions...")
            self.predictions = self.prediction_strategy.obtain_predictions(self.models, self.datasetsTesting)

            print(f"{exp_tag} [Phase 4/5] Evaluating metrics...")
            self.metrics_values = self.evaluation_strategies.compute(self.datasetsTesting, self.predictions)

            print(f"{exp_tag} [Phase 5/5] Saving results...")
            self.save_strategy.save(self.metrics_values, self.experimentName)

        print("\n" + "=" * 65)
        print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
        print("=" * 65)

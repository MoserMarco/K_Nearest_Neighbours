from Experiments.BaseExperiment import BaseExperiment

from Strategies.TrainingModelsStrategies.TrainingModelsStrategies import KNearestNeighboursTrainingStrategy
from Strategies.DatasetStrategies.DatasetStrategies import MultiSplitDatasetStrategy
from Strategies.EvaluationStrategies.EvaluationStrategies import *
from Strategies.PredictionStrategies.PredictionStrategies import LoopPredictionStrategy
from Strategies.PlotStrategies.PlotStrategies import LinePlotStrategy
from Strategies.IndipendentVariablesStrategies.IndipendentVariableStrategies import LinearIndipendentVariableStrategy


class KnnDifferentK(BaseExperiment):

    def __init__(self, k_values, sample_limits, test_sizes, **kwargs):
        self.k_values = k_values
        self.sample_limits = sample_limits
        self.test_sizes = test_sizes
        super().__init__(**kwargs)

    def setStrategies(self, dataset_strategy=None, trainModels_strategy=None, prediction_strategy=None,
                      indipendentVariable_strategy=None, evaluation_strategies=None, plot_strategy=None):

        if self.dataset_strategy is None and dataset_strategy is None:

            self.dataset_strategy = MultiSplitDatasetStrategy(
                sample_limits=self.sample_limits,
                test_sizes=self.test_sizes
            )

        if self.trainModels_strategy is None and trainModels_strategy is None:
            self.trainModels_strategy = KNearestNeighboursTrainingStrategy(k_values=self.k_values)

        if self.prediction_strategy is None and prediction_strategy is None:
            self.prediction_strategy = LoopPredictionStrategy()

        if self.indipendentVariable_strategy is None and indipendentVariable_strategy is None:
            self.indipendentVariable_strategy = LinearIndipendentVariableStrategy(x_values=self.k_values)

        if self.evaluation_strategies is None and evaluation_strategies is None:
            self.evaluation_strategies = AccuracyStrategy()

        if self.plot_strategy is None and plot_strategy is None:
            legend = []
            for ds, ts in zip(self.sample_limits, self.test_sizes):
                legend.append(f"Training Size = {int(ds * (1 - ts))}")
            self.plot_strategy = LinePlotStrategy(
                title="MNIST Classification: KNN Accuracy",
                xlabel="Number of Neighbors (K)",
                ylabel="Accuracy",
                legend=legend,
            )

        # 2. Aggiornamento selettivo nel caso vengano passati argomenti espliciti (es. setStrategies(evaluation_strategies=...))
        if dataset_strategy is not None:
            self.dataset_strategy = dataset_strategy
        if trainModels_strategy is not None:
            self.trainModels_strategy = trainModels_strategy
        if prediction_strategy is not None:
            self.prediction_strategy = prediction_strategy
        if indipendentVariable_strategy is not None:
            self.indipendentVariable_strategy = indipendentVariable_strategy
        if evaluation_strategies is not None:
            self.evaluation_strategies = evaluation_strategies
        if plot_strategy is not None:
            self.plot_strategy = plot_strategy

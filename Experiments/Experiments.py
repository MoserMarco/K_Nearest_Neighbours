from Experiments.BaseExperiment import BaseExperiment

from Strategies.DatasetLoaderStrategies.DatasetLoaderStrategies import *
from Strategies.DataPreprocessorStrategies.DataPreprocessorStrategies import *
from Strategies.TrainingModelsStrategies.TrainingModelsStrategies import *

from Strategies.EvaluationStrategies.EvaluationStrategies import *
from Strategies.PredictionStrategies.PredictionStrategies import LoopPredictionStrategy
from Strategies.SaveStrategies.SaveStartegies import CSVSaverStrategy


class GenericExperiment(BaseExperiment):

    def __init__(self, experimetName="GenericExperiment", numberOfExperiments=10):
        super().__init__(experimetName, numberOfExperiments)

    def setStrategies(self,
                      datasetLoader_strategy=None,
                      datasetPreprocessor_strategy=None,
                      trainModels_strategy=None,
                      prediction_strategy=None,
                      evaluation_strategies=None,
                      save_strategy=None):

        # DEFAULT Config
        defaultConfigForDatsetLoader_strategy = self.datasetLoader_strategy is None and datasetLoader_strategy is None
        defaultConfigForDatsetPreprocessor_strategy = self.datasetPreprocessor_strategy is None and datasetPreprocessor_strategy is None
        defaultConfigTrainModels_strategy = self.trainModels_strategy is None and trainModels_strategy is None
        defaultConfigForPrediction_strategy = self.prediction_strategy is None and prediction_strategy is None
        defaultConfigForEvaluation_strategies = self.evaluation_strategies is None and evaluation_strategies is None
        defaultConfigForSave_startegy = self.save_strategy is None and save_strategy is None

        if defaultConfigForDatsetLoader_strategy:
            self.datasetLoader_strategy = MNISTDatasetLoader()
        if defaultConfigForDatsetPreprocessor_strategy:
            self.datasetPreprocessor_strategy = MultiSplitPreprocessorStrategy(sample_limits=[500],
                                                                                 test_sizes=[0.2])
        if defaultConfigTrainModels_strategy:
            self.trainModels_strategy = KNearestNeighboursTrainingStrategy(k_values=[1,  3,  5,  7,  9])
        if defaultConfigForPrediction_strategy:
            self.prediction_strategy = LoopPredictionStrategy()
        if defaultConfigForEvaluation_strategies:
            self.evaluation_strategies = AccuracyStrategy()
        if defaultConfigForSave_startegy:
            self.save_strategy = CSVSaverStrategy()
        # END DEFAULT Config


        if datasetLoader_strategy is not None:
            self.datasetLoader_strategy = datasetLoader_strategy
        if datasetPreprocessor_strategy is not None:
            self.datasetPreprocessor_strategy = datasetPreprocessor_strategy
        if trainModels_strategy is not None:
            self.trainModels_strategy = trainModels_strategy
        if prediction_strategy is not None:
            self.prediction_strategy = prediction_strategy
        if evaluation_strategies is not None:
            self.evaluation_strategies = evaluation_strategies
        if save_strategy is not None:
            self.save_strategy = save_strategy





class KNNDifferentK(BaseExperiment):

    def __init__(self, experimetName="KNNDifferentK", numberOfExperiments=10,
                 k_values=[1,  3,  5,  7,  9],
                 sample_limits=[500], test_sizes=[0.2]):
        self.k_values = k_values
        self.sample_limits = sample_limits
        self.test_sizes = test_sizes
        super().__init__(experimetName, numberOfExperiments)

    def setStrategies(self,
                      datasetLoader_strategy=None,
                      datasetPreprocessor_strategy=None,
                      trainModels_strategy=None,
                      prediction_strategy=None,
                      evaluation_strategies=None,
                      save_strategy=None):

        # DEFAULT Config
        defaultConfigForDatsetLoader_strategy = self.datasetLoader_strategy is None and datasetLoader_strategy is None
        defaultConfigForDatsetPreprocessor_strategy = self.datasetPreprocessor_strategy is None and datasetPreprocessor_strategy is None
        defaultConfigTrainModels_strategy = self.trainModels_strategy is None and trainModels_strategy is None
        defaultConfigForPrediction_strategy = self.prediction_strategy is None and prediction_strategy is None
        defaultConfigForEvaluation_strategies = self.evaluation_strategies is None and evaluation_strategies is None
        defaultConfigForSave_startegy = self.save_strategy is None and save_strategy is None

        if defaultConfigForDatsetLoader_strategy:
            self.datsetLoader_strategy = MNISTDatasetLoader()
        if defaultConfigForDatsetPreprocessor_strategy:
            self.datsetPreprocessor_strategy = MultiSplitPreprocessorStrategy(sample_limits=self.sample_limits,
                                                                              test_sizes=self.test_sizes)
        if defaultConfigTrainModels_strategy:
            self.trainModels_strategy = KNearestNeighboursTrainingStrategy(k_values=self.k_values)
        if defaultConfigForPrediction_strategy:
            self.prediction_strategy = LoopPredictionStrategy()
        if defaultConfigForEvaluation_strategies:
            self.evaluation_strategies = AccuracyStrategy()
        if defaultConfigForSave_startegy:
            self.save_strategy = CSVSaverStrategy()
        # END DEFAULT Config


        if datasetLoader_strategy is not None:
            self.datasetLoader_strategy = datasetLoader_strategy
        if datasetPreprocessor_strategy is not None:
            self.datasetPreprocessor_strategy = datasetPreprocessor_strategy
        if trainModels_strategy is not None:
            self.trainModels_strategy = trainModels_strategy
        if prediction_strategy is not None:
            self.prediction_strategy = prediction_strategy
        if evaluation_strategies is not None:
            self.evaluation_strategies = evaluation_strategies
        if save_strategy is not None:
            self.save_strategy = save_strategy


class MLRDifferentC(BaseExperiment):

    def __init__(self, experimetName="MLRDifferentCTest", numberOfExperiments=10,
                 c_values=[ 0.01, 0.1, 1.0,  10.0,  100.0],
                 sample_limits=[500], test_sizes=[0.2]):
        self.c_values = c_values
        self.sample_limits = sample_limits
        self.test_sizes = test_sizes
        super().__init__(experimetName, numberOfExperiments)

    def setStrategies(self,
                      datasetLoader_strategy=None,
                      datasetPreprocessor_strategy=None,
                      trainModels_strategy=None,
                      prediction_strategy=None,
                      evaluation_strategies=None,
                      save_strategy=None):

        # DEFAULT Config
        defaultConfigForDatsetLoader_strategy = self.datasetLoader_strategy is None and datasetLoader_strategy is None
        defaultConfigForDatsetPreprocessor_strategy = self.datasetPreprocessor_strategy is None and datasetPreprocessor_strategy is None
        defaultConfigTrainModels_strategy = self.trainModels_strategy is None and trainModels_strategy is None
        defaultConfigForPrediction_strategy = self.prediction_strategy is None and prediction_strategy is None
        defaultConfigForEvaluation_strategies = self.evaluation_strategies is None and evaluation_strategies is None
        defaultConfigForSave_startegy = self.save_strategy is None and save_strategy is None

        if defaultConfigForDatsetLoader_strategy:
            self.datsetLoader_strategy = MNISTDatasetLoader()
        if defaultConfigForDatsetPreprocessor_strategy:
            self.datsetPreprocessor_strategy = MultiSplitPreprocessorStrategy(
                sample_limits=self.sample_limits,
                test_sizes=self.test_sizes)
        if defaultConfigTrainModels_strategy:
            self.trainModels_strategy = MultinomialLogisticRegressionTrainingStrategy(c_values=self.c_values)
        if defaultConfigForPrediction_strategy:
            self.prediction_strategy = LoopPredictionStrategy()
        if defaultConfigForEvaluation_strategies:
            self.evaluation_strategies = AccuracyStrategy()
        if defaultConfigForSave_startegy:
            self.save_startegy = CSVSaverStrategy()
        # END DEFAULT Config

        if datasetLoader_strategy is not None:
            self.datsetLoader_strategy = datasetLoader_strategy
        if datasetPreprocessor_strategy is not None:
            self.datsetPreprocessor_strategy = datasetPreprocessor_strategy

        if trainModels_strategy is not None:
            self.trainModels_strategy = trainModels_strategy
        if prediction_strategy is not None:
            self.prediction_strategy = prediction_strategy
        if evaluation_strategies is not None:
            self.evaluation_strategies = evaluation_strategies
        if save_strategy is not None:
            self.save_startegy = save_strategy


class SVCDifferentC(BaseExperiment):

    def __init__(self, experimetName="SVCDifferentC", numberOfExperiments=10,
                 c_values=[ 0.01, 0.1,  1.0,  10.0,  100.0],
                 sample_limits=[500], test_sizes=[0.2]):
        self.c_values = c_values
        self.sample_limits = sample_limits
        self.test_sizes = test_sizes
        super().__init__(experimetName, numberOfExperiments)

    def setStrategies(self,
                      datasetLoader_strategy=None,
                      datasetPreprocessor_strategy=None,
                      trainModels_strategy=None,
                      prediction_strategy=None,
                      evaluation_strategies=None,
                      save_strategy=None):

        # DEFAULT Config
        defaultConfigForDatsetLoader_strategy = self.datasetLoader_strategy is None and datasetLoader_strategy is None
        defaultConfigForDatsetPreprocessor_strategy = self.datasetPreprocessor_strategy is None and datasetPreprocessor_strategy is None
        defaultConfigTrainModels_strategy = self.trainModels_strategy is None and trainModels_strategy is None
        defaultConfigForPrediction_strategy = self.prediction_strategy is None and prediction_strategy is None
        defaultConfigForEvaluation_strategies = self.evaluation_strategies is None and evaluation_strategies is None
        defaultConfigForSave_startegy = self.save_strategy is None and save_strategy is None

        if defaultConfigForDatsetLoader_strategy:
            self.datsetLoader_strategy = MNISTDatasetLoader()
        if defaultConfigForDatsetPreprocessor_strategy:
            self.datsetPreprocessor_strategy = MultiSplitPreprocessorStrategy(
                sample_limits=self.sample_limits,
                test_sizes=self.test_sizes)
        if defaultConfigTrainModels_strategy:
            self.trainModels_strategy = SupportVectorMachineTrainingStrategy(c_values=self.c_values)
        if defaultConfigForPrediction_strategy:
            self.prediction_strategy = LoopPredictionStrategy()
        if defaultConfigForEvaluation_strategies:
            self.evaluation_strategies = AccuracyStrategy()
        if defaultConfigForSave_startegy:
            self.save_startegy = CSVSaverStrategy()
        # END DEFAULT Config

        if datasetLoader_strategy is not None:
            self.datsetLoader_strategy = datasetLoader_strategy
        if datasetPreprocessor_strategy is not None:
            self.datsetPreprocessor_strategy = datasetPreprocessor_strategy
        if trainModels_strategy is not None:
            self.trainModels_strategy = trainModels_strategy
        if prediction_strategy is not None:
            self.prediction_strategy = prediction_strategy
        if evaluation_strategies is not None:
            self.evaluation_strategies = evaluation_strategies
        if save_strategy is not None:
            self.save_startegy = save_strategy
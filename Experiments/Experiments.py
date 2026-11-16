from Experiments.BaseExperiment import BaseExperiment


from Strategies.DatasetLoaderStrategies.DatasetLoaderStrategies import *
from Strategies.DataPreprocessorStrategies.DataPreprocessorStrategies import *
from Strategies.TrainingModelsStrategies.TrainingModelsStrategies import *

from Strategies.EvaluationStrategies.EvaluationStrategies import *
from Strategies.PredictionStrategies.PredictionStrategies import LoopPredictionStrategy
from Strategies.SaveStrategies.SaveStartegies import CSVSaverStrategy


class KNNDifferentK(BaseExperiment):

    def __init__(self, experimetName = "KNNDifferentK.csv",numberOfExperiments = 10, k_values = [1,3,5,7,9], sample_limits = [50,100,200,400,800], test_sizes = [0.2,0.2,0.2,0.2,0.2]):
        self.k_values = k_values
        self.sample_limits = sample_limits
        self.test_sizes = test_sizes
        super().__init__(experimetName,numberOfExperiments)



    def setStrategies(self,
                      datsetLoader_strategy=None,
                      datsetPreprocessor_strategy=None,
                      trainModels_strategy=None,
                      prediction_strategy=None,
                      evaluation_strategies=None,
                      save_startegy = None):


        #DEFAULT Config
        #defaultConfigForDataset_strategy = self.dataset_strategy is None and dataset_strategy is None
        defaultConfigForDatsetLoader_strategy = self.datsetLoader_strategy is None and datsetLoader_strategy is None
        defaultConfigForDatsetPreprocessor_strategy = self.datsetPreprocessor_strategy is None and datsetPreprocessor_strategy is None

        defaultConfigTrainModels_strategy = self.trainModels_strategy is None and trainModels_strategy is None
        defaultConfigForPrediction_strategy = self.prediction_strategy is None and prediction_strategy is None
        defaultConfigForEvaluation_strategies = self.evaluation_strategies is None and evaluation_strategies is None
        defaultConfigForSave_startegy = self.save_startegy is None and save_startegy is None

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
            self.save_startegy = CSVSaverStrategy(filename=self.experimentName)

        #END DEFAULT Config


        """
        if dataset_strategy is not None:
            self.dataset_strategy = dataset_strategy
            """
        if datsetLoader_strategy is not None:
            self.datsetLoader_strategy = datsetLoader_strategy
        if datsetPreprocessor_strategy is not None:
            self.datsetPreprocessor_strategy = datsetPreprocessor_strategy

        if trainModels_strategy is not None:
            self.trainModels_strategy = trainModels_strategy
        if prediction_strategy is not None:
            self.prediction_strategy = prediction_strategy
        if evaluation_strategies is not None:
            self.evaluation_strategies = evaluation_strategies
        if save_startegy is not None:
            self.save_startegy = save_startegy



from Strategies.TrainingModelsStrategies.TrainingModelsStrategies import KNearestNeighboursTrainingStrategy

from Strategies.DatasetStrategies.DatasetStrategies import MultiSplitDatasetStrategy
from Strategies.EvaluationStrategies.EvaluationStrategies import *

from Strategies.PredictionStrategies.PredictionStrategies import LoopPredictionStrategy
from Strategies.PlotStrategies.PlotStrategies import LinePlotStrategy
from Strategies.IndipendentVariablesStrategies.IndipendentVariableStrategies import LinearIndipendentVariableStrategy

if __name__ == '__main__':
    k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

    #dataset_strategy = SingleSplitDatasetStrategy(test_size=0.1,sample_limit=1000)
    dataset_strategy = MultiSplitDatasetStrategy(sample_limits=[50,100,200,400,800],test_sizes=[0.2,0.2,0.2,0.2,0.2])
    trainModels_strategy = KNearestNeighboursTrainingStrategy()
    prediction_strategy = LoopPredictionStrategy()
    indipendentVariable_strategy = LinearIndipendentVariableStrategy()
    evaluation_strategies = AccuracyStrategy()
    plot_strategy = LinePlotStrategy(
    title="MNIST Classification: KNN Accuracy",
    xlabel="Number of Neighbors (K)",
    ylabel="Accuracy",
    legend=["Training Size = 50","Training Size = 100","Training Size = 200","Training Size = 400","Training Size = 800"],
)

    dataset = dataset_strategy.prepare_data()
    datasetsTraining = dataset["train"]
    datasetsTesting = dataset["test"]
    models = trainModels_strategy.train(dataset = datasetsTraining,  k_values = k_values)


    predictions = prediction_strategy.obtain_predictions(models, datasetsTesting)
    x_values = indipendentVariable_strategy.get_x_values(x_values = k_values)

    y_values = evaluation_strategies.compute(datasetsTesting,predictions)

    plot_strategy.plot(x_values,y_values)
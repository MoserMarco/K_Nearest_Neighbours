
from Strategies.TrainingModelsStrategies.BaseModelStrategy import KMeansTrainingStrategy
from Strategies.DatasetStrategies.SingleSplitDatasetStrategy import SingleSplitDatasetStrategy
from Strategies.EvaluationStrategies.AccuracyStrategy import AccuracyStrategy
from Strategies.PredictionStrategies.BasePredictionStrategies import LoopPredictionStrategy
from Strategies.PlotStrategies.LinePlotStrategy import LinePlotStrategy
from Strategies.IndipendentVariablesStrategies.LinearIndipendentVariableStrategy import LinearIndipendentVariableStrategy
if __name__ == '__main__':
    k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

    dataset_strategy = SingleSplitDatasetStrategy(test_size=0.1,sample_limit=1000)
    trainModels_strategy = KMeansTrainingStrategy()
    prediction_strategy = LoopPredictionStrategy()
    indipendentVariable_strategy = LinearIndipendentVariableStrategy()
    evaluation_strategies = AccuracyStrategy()
    plot_strategy = LinePlotStrategy(
    title="MNIST Classification: KNN Accuracy (Train: 900, Test: 100)",
    xlabel="Number of Neighbors (k)",
    ylabel="Accuracy",
    legend=["KNN Classifier"],
)

    dataset = dataset_strategy.prepare_data()
    datasetsTraining = dataset["train"]
    datasetsTesting = dataset["test"]
    models = trainModels_strategy.train(dataset = datasetsTraining,  k_values = k_values)


    predictions = prediction_strategy.obtain_predictions(models, datasetsTesting)
    x_values = indipendentVariable_strategy.get_x_values(x_values = k_values)

    y_values = evaluation_strategies.compute(datasetsTesting['test1'],predictions['test1'])

    plot_strategy.plot(x_values,y_values)
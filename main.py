

from pathlib import Path

from Analysis.ExperimentDataManager import ExperimentDataManager
from Analysis.PlotStrategies.PlotStrategies import *
from Experiments.Experiments import *
from Experiments.Strategies.DataPreprocessorStrategies.DataPreprocessorStrategies import MultiSplitPreprocessorStrategy
from Experiments.Strategies.DatasetLoaderStrategies.DatasetLoaderStrategies import MNISTDatasetLoader, \
    NoisyMNISTDatasetLoader
from Experiments.Strategies.EvaluationStrategies.EvaluationStrategies import AccuracyStrategy
from Experiments.Strategies.PredictionStrategies.PredictionStrategies import LoopPredictionStrategy
from Experiments.Strategies.SaveStrategies.SaveStartegies import CSVSaverStrategy
from Experiments.Strategies.TrainingModelsStrategies.TrainingModelsStrategies import KNearestNeighboursTrainingStrategy, \
    MultinomialLogisticRegressionTrainingStrategy, SupportVectorMachineTrainingStrategy

if __name__ == '__main__':
    # ==============================================================================
    # Execute the experiments and store the data
    #
    # In the first part of the main script, 4 different scenarios are analyzed:
    #   1. k-NN with MNIST
    #   2. k-NN with MNIST with the addition of simulated error
    #   3. Multinomial logistic regression with MNIST
    #   4. SVC with MNIST (all SVC data were not reported in the final report,
    #      but the code and the obtained results are kept in the repository)
    #
    # NOTE: The code that runs the experiments has been commented out because the
    # results of the experiments are already stored in the repository under `Results/RawResults/`.
    # You can therefore avoid re-running the experiments, as their execution
    # could take up to several hours.
    # ==============================================================================

    # ==============================================================================
    # Experiment parameters
    # ==============================================================================

    # Names of the experiment scenarios:
    #   - KNNDifferentK: k-NN on MNIST
    #   - KNNDifferentKErrorMnist: k-NN on MNIST with simulated error
    #   - MLRDifferentC: Multinomial logistic regression on MNIST
    #   - SVCDifferentC: Support Vector Classifier (SVC) on MNIST
    experimentName = ["KNNDifferentK", "KNNDifferentKErrorMnist", "MLRDifferentC", "SVCDifferentC"]

    #Number of runs per scenario (train/test splits are resampled on each run)
    numberOfExperiments = 10

    # Number of neighbors (k) tested in Scenarios 1 and 2 (k-NN)
    k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

    # Regularization parameter C (inverse of regularization strength) tested in
    # Scenarios 3 and 4 (Multinomial Logistic Regression and SVC)
    c_values = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 50.0, 100.0]

    # (total_samples, test_ratio) -> (train_size, test_size) pairs evaluated in the experiments:
    #   (150,         0.66)       ->   (50,       100)
    #   (200,         0.50)       ->   (100,      100)
    #   (300,         0.33)       ->   (200,      100)
    #   (500,         0.20)       ->   (400,      100)
    #   (900,         0.11)       ->   (800,      100)
    sample_limits = [150, 200, 300, 500, 900]
    test_sizes = [0.6666, 0.5, 0.3333, 0.2, 0.1111]

    # ==============================================================================
    # Execution of the scenarios
    # ==============================================================================

    # Run all 4 scenarios using a generic experiment
    # (equivalent to the preset experiment execution below, but using one single different class 'GenericExperiment')


    # datasetLoader_strategy = MNISTDatasetLoader()
    # datasetPreprocessor_strategy = MultiSplitPreprocessorStrategy(sample_limits=sample_limits,test_sizes=test_sizes)
    # trainModels_strategy = KNearestNeighboursTrainingStrategy(k_values=k_values)
    # prediction_strategy = LoopPredictionStrategy()
    # evaluation_strategies = AccuracyStrategy()
    # save_strategy = CSVSaverStrategy()
    # genericExperiment = GenericExperiment(experimentName[0], numberOfExperiments)
    # genericExperiment.setStrategies(datasetLoader_strategy=datasetLoader_strategy,
    #                                 datasetPreprocessor_strategy=datasetPreprocessor_strategy,
    #                                 trainModels_strategy=trainModels_strategy,
    #                                 prediction_strategy=prediction_strategy,
    #                                 evaluation_strategies=evaluation_strategies,
    #                                 save_strategy=save_strategy
    # )
    # genericExperiment.run()
    #
    # genericExperiment.setExperimentName(experimentName[1])
    # genericExperiment.setStrategies(datasetLoader_strategy=NoisyMNISTDatasetLoader())
    # genericExperiment.run()
    #
    # genericExperiment.setExperimentName(experimentName[2])
    # genericExperiment.setNumberOfExperiments(numberOfExperiments//10)
    # genericExperiment.setStrategies(datasetLoader_strategy=datasetLoader_strategy,
    #                                 trainModels_strategy=MultinomialLogisticRegressionTrainingStrategy(c_values=c_values,)
    #                                 )
    # genericExperiment.run()
    #
    # genericExperiment.setExperimentName(experimentName[3])
    # genericExperiment.setNumberOfExperiments(numberOfExperiments)
    # genericExperiment.setStrategies(trainModels_strategy=SupportVectorMachineTrainingStrategy(c_values=c_values,))
    # genericExperiment.run()

    # ==============================================================================
    # Execution of the scenarios (preset configurations)
    # ==============================================================================

    # Run the scenarios using predefined/default experiment configurations rather than the generic experiment runner

    # Exp1 = KNNDifferentK(experimetName = experimentName[0],
    #                      numberOfExperiments = numberOfExperiments,
    #                      k_values = k_values,
    #                      sample_limits = sample_limits,
    #                      test_sizes = test_sizes,)
    # Exp1.run()
    # Exp2 = KNNDifferentK(experimetName=experimentName[1],
    #                      numberOfExperiments=numberOfExperiments,
    #                      k_values=k_values,
    #                      sample_limits=sample_limits,
    #                      test_sizes=test_sizes, )
    # Exp2.setStrategies(datasetLoader_strategy=NoisyMNISTDatasetLoader())
    # Exp2.run()
    # Exp3 = MLRDifferentC(experimetName=experimentName[2],
    #                      numberOfExperiments=numberOfExperiments//10,
    #                      c_values=c_values,
    #                      sample_limits=sample_limits,
    #                      test_sizes=test_sizes, )
    # Exp3.run()
    # Exp4 = SVCDifferentC(experimetName=experimentName[3],
    #                      numberOfExperiments=numberOfExperiments,
    #                      c_values=c_values,
    #                      sample_limits=sample_limits,
    #                      test_sizes=test_sizes, )
    # Exp4.run()

    # ==============================================================================
    # Load raw results and generate plots
    #
    # Second part of the main script: reads the precomputed experiment outputs from
    # `Results/RawResults/` and generates the corresponding plots in
    # `Results/Graphs/`, avoiding costly re-executions of the experiments.
    # ==============================================================================

    # ==============================================================================
    # Configuration of the graphs
    # ==============================================================================


    # Directory containing the precomputed raw experiment results relative to this script
    pathData = Path(__file__).resolve().parents[0]/ "Results" / "RawResults"

    # Output directory where the generated plot files will be saved
    pathGraphs = Path(__file__).resolve().parents[0]/ "Results" / "Graphs"

    # Titles for each of the four scenario plots (k-NN, noisy k-NN, MLR, SVC, comparison between k-NN and MLR)
    GraphTitle = ["MNIST: KNN Classification Accuracy",
                  "MNIST (with Artificially Generated Errors): KNN Classification Accuracy",
                  "MNIST: MLR Classification Accuracy",
                  "MNIST: SVC Classification Accuracy",
                  "MNIST: KNN and  MLR Comparison"]

    # X-axis labels:
    # index 0 for k-NN scenarios (K),
    # index 1 for MLR/SVC scenarios (C),
    # index 2 for comparison between k-NN and MLR
    X_axis = ["Number of Neighbours (K)", "Inverse of regularization strength (C)","Size Of Training Datasets"]

    # Common Y-axis label across all accuracy plots
    Y_axis = "Accuracy"

    # Build legend labels showing the effective training set size for each (dataset size, test ratio) pair
    legend = []
    for (dataset,test) in zip(sample_limits,test_sizes):
        legend.append(f"Training Dataset Size: {int(dataset*(1-test))}")

    # Create one ExperimentDataManager per scenario to load its corresponding CSV from `Results/RawResults/`
    dataManagers = []
    for experiment in experimentName:
        dataManagers.append(ExperimentDataManager(str(pathData / experiment)+".csv"))

    # ==============================================================================
    # Plot generation
    # ==============================================================================

    # Generate full line plots for all 4 scenarios across all hyperparameter values
    # (kept in the code, though not all were included in the final report)
    for expIndex in range(4):
            LinePlotStrategy(title=GraphTitle[expIndex],
                             xlabel=X_axis[expIndex // 2],
                             ylabel=Y_axis,
                             legend=legend,
                             output_dir=str(pathGraphs),
                             filename=experimentName[expIndex]
                             ).plot(
                x_data=dataManagers[expIndex].get_models(),
                y_dict=dataManagers[expIndex].get_data_swapped(),
                x_axis=k_values if expIndex < 2 else c_values)

    # Generate focused k-NN line plots (standard MNIST and noisy MNIST) using only
    # the first 5 odd K values (K = 1, 3, 5, 7, 9 -> slice [:10:2])
    for expIndex in range(2):
            LinePlotStrategy(title=GraphTitle[expIndex],
                             xlabel=X_axis[expIndex // 2],
                             ylabel=Y_axis,
                             legend=legend,
                             output_dir = str(pathGraphs),
                             filename =experimentName[expIndex] + "OddK"
                             ).plot(
                x_data=dataManagers[expIndex].get_models()[:10:2],
                y_dict=dataManagers[expIndex].get_data_swapped(models_list= dataManagers[expIndex].get_models()[:10:2],    ),
                x_axis=k_values[:10:2])

    # Select one representative model from k-NN (K = 1) and one from MLR
    # (C = 1.0) to compare them side by side across dataset sizes
    models_KNN_vs_MLR = [
               dataManagers[0].get_models()[0],
               dataManagers[2].get_models()[4]
    ]

    # Merge the selected model series from k-NN and MLR into a single dictionary
    data_KNN_vs_MLR = (
            dataManagers[0].get_data(models_list=[models_KNN_vs_MLR[0]])
            | dataManagers[2].get_data(models_list=[models_KNN_vs_MLR[1]])
    )

    #Obtain values on the axis X for the graph of the comparison between k-NN and MLR
    xAxis_KNN_vs_MLR = []
    for (dataset,test) in zip(sample_limits,test_sizes):
        xAxis_KNN_vs_MLR.append(int(dataset*(1-test)))

    # Generate the grouped bar chart comparing k-NN and MLR across training sizes
    BarPlotStrategy(title=GraphTitle[4],
                     xlabel=X_axis[2],
                     ylabel=Y_axis,
                     legend=models_KNN_vs_MLR,
                     output_dir=str(pathGraphs),
                     filename = "KNN_vs_MLR"
                     ).plot(
        x_data=dataManagers[0].get_datasets(),
        y_dict=data_KNN_vs_MLR,
        x_axis=xAxis_KNN_vs_MLR)








from Strategies.EvaluationStrategies.EvaluationStrategies import *
from Strategies.PlotStrategies.PlotStrategies import BarPlotStrategy
from Experiments.Experiments import KnnDifferentK


if __name__ == '__main__':
    k_values = []
    for i in range(1,15):
        k_values.append(i)

    datasets_sizes = [ 50, 100, 200, 400, 800]
    test_sizes = [0.2, 0.2, 0.2, 0.2, 0.2]

    legend =[]
    for ds, ts in zip(datasets_sizes,test_sizes):
        legend.append(f"Training Size = {int(ds * (1 - ts))}")



    Exp1 = KnnDifferentK(k_values = k_values,sample_limits = datasets_sizes, test_sizes = test_sizes )
    Exp1.run()

    Exp2 = KnnDifferentK(k_values=k_values, sample_limits=datasets_sizes, test_sizes=test_sizes)
    Exp2.setStrategies(

        evaluation_strategies = ErrorStrategy(),

        plot_strategy = BarPlotStrategy(
            title="MNIST Classification: KNN Error",
            xlabel="Number of Neighbors (K)",
            ylabel="Error",
            legend = legend
        )


    )
    Exp2.run()




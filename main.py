
from Experiments.Experiments import *
from Analysis.ExperimentDataManager import ExperimentDataManager
from Analysis.PlotStrategies.PlotStrategies import *

if __name__ == '__main__':

    KNNDifferentK().run()

    dmanager = ExperimentDataManager("./Results/RawResults/KNNDifferentK.csv")
    legend = []
    for d in dmanager.get_datasets():
        legend.append(f"Training Dataset Size: {d.split('_')[2]}")

    plotter = LinePlotStrategy(title = "MINIST Classification: KNN Accuracy",
                               xlabel = "Numbers Of Neighbours (K)",
                               ylabel = "Accuracy",
                               legend = legend,
                               output_dir = "./Results/Graphs/KNN_Accuracy")

    axisx = []
    for m in dmanager.get_models():
        axisx.append(f"{m.split('=')[1].split(')')[0]}")

    print(axisx)
    plotter.plot(dmanager.get_models(), dmanager.get_data_swapped(),axisx )





from Experiments.ClassificationModels.ClassificationModels import KNearestNeighbors, MultinomialLogisticRegression, \
    SupportVectorMachineClassifier
from Experiments.Strategies.TrainingModelsStrategies.BaseTrainingModelStrategy import BaseTrainingModelStrategy



class KNearestNeighboursTrainingStrategy(BaseTrainingModelStrategy):
    """Concrete Strategy: trains a KMeans model using the dataset predictors."""

    def __init__(self, k_values = [5]):
        self.k_values = k_values
        pass
    def train(self, dataset):
        models = {}

        for k in self.k_values:
            for key_dataSet, value in dataset.items():
                model_name = f"KNN (K={k})"
                dict_key = (key_dataSet, model_name)

                modelk = KNearestNeighbors(k=k)
                modelk.fit(
                    training_predictors=dataset[key_dataSet]["predictors"],
                    training_labels=dataset[key_dataSet]["targets"]
                )

                models[dict_key] = modelk

        return models

class MultinomialLogisticRegressionTrainingStrategy(BaseTrainingModelStrategy):
    """
    Concrete Strategy: trains multiple Multinomial Logistic Regression models
    across different C regularization values using the dataset predictors.
    """

    def __init__(self, c_values=[1.0]):
        """
        Initializes the strategy with a list of C values.
        If no list is provided, defaults to a standard selection of C hyperparameter values.
        """

        self.c_values = c_values

    def train(self, dataset):
        models = {}

        for c in self.c_values:
            for key_dataset, value in dataset.items():

                model_name = f"MLR (C={c})"
                dict_key = (key_dataset, model_name)


                model_c = MultinomialLogisticRegression(C=c)
                model_c.fit(
                    training_predictors=dataset[key_dataset]["predictors"],
                    training_labels=dataset[key_dataset]["targets"]
                )

                models[dict_key] = model_c

        return models

class SupportVectorMachineTrainingStrategy(BaseTrainingModelStrategy):
    """
    Concrete Strategy: trains multiple Support Vector Machine (SVM) models
    across different C regularization values using the dataset predictors.
    """

    def __init__(self, c_values=[1.0]):
        """
        Initializes the strategy with a list of C values.
        If no list is provided, defaults to a standard selection of C hyperparameter values.
        """

        self.c_values = c_values

    def train(self, dataset):
        models = {}

        for c in self.c_values:
            for key_dataset, value in dataset.items():

                model_name = f"SVM (C={c})"
                dict_key = (key_dataset, model_name)

                model_svm = SupportVectorMachineClassifier(C=c)
                model_svm.fit(
                    training_predictors=dataset[key_dataset]["predictors"],
                    training_labels=dataset[key_dataset]["targets"]
                )

                models[dict_key] = model_svm

        return models


class KNN_MLR_SVC_TrainingStrategy(BaseTrainingModelStrategy):
    """Concrete Strategy: trains a KMeans model using the dataset predictors."""

    def __init__(self, KNN_k_values = [5], MLR_c_values = [1.0], SVC_c_values = [1.0]):
        self.KNN_k = KNN_k_values
        self.MLR_c = MLR_c_values
        self.SVC_c = SVC_c_values
        pass
    def train(self, dataset):
        all_models = {}
        KNN_models = KNearestNeighboursTrainingStrategy(self.KNN_k).train(dataset)
        MLR_models = MultinomialLogisticRegressionTrainingStrategy(self.MLR_c).train(dataset)
        SVC_models = SupportVectorMachineTrainingStrategy(self.SVC_c).train(dataset)
        all_models.update(KNN_models)
        all_models.update(MLR_models)
        all_models.update(SVC_models)

        return all_models


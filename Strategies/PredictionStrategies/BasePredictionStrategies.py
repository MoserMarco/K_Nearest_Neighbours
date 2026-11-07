from abc import ABC, abstractmethod


class PredictionStrategy(ABC):
    """Abstract Base Class (Strategy) for Phase 2: Model training and prediction."""

    @abstractmethod
    def obtain_predictions(self, models , train_data, test_data) :
        """Trains each model in the dictionary and returns a dictionary of predictions."""
        pass


class LoopPredictionStrategy(PredictionStrategy):
    """Concrete Strategy: iterates through a dictionary of models,

    fits each model using the training data, predicts on the test data,
    and stores the results in a prediction dictionary.
    """

    def obtain_predictions(self, models, test_data) :
        predictions = {}

        print("Starting prediction loop across models...")
       # print(models)

        for dateasetkey, test_data in test_data.items():
            model_dic = models["train"+dateasetkey[-1:]]
            #print(model_dic)
            test_predictors = test_data["predictors"]
            if dateasetkey not in predictions:
              predictions[dateasetkey] = {}
            for modelkey, model in model_dic.items():

                y_pred = model.predict(test_predictors)
                predictions[dateasetkey][modelkey] = y_pred


        print("All model predictions obtained successfully.")
        return predictions
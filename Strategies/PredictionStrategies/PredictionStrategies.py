from Strategies.PredictionStrategies.BasePredictionStrategies import BasePredictionStrategy


class LoopPredictionStrategy(BasePredictionStrategy):
    """Concrete Strategy: iterates through a dictionary of models,

    fits each model using the training data, predicts on the test data,
    and stores the results in a prediction dictionary.
    """

    def obtain_predictions(self, models, test_data) :
        predictions = {}

        print("Starting prediction loop across models...")


        for dateasetkey, test_data in test_data.items():
            model_dic = models[dateasetkey]

            test_predictors = test_data["predictors"]
            if dateasetkey not in predictions:
              predictions[dateasetkey] = {}
            for modelkey, model in model_dic.items():

                y_pred = model.predict(test_predictors)
                predictions[dateasetkey][modelkey] = y_pred


        print("All model predictions obtained successfully.")
        return predictions
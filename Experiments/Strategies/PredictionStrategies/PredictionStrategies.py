from Experiments.Strategies.PredictionStrategies.BasePredictionStrategies import BasePredictionStrategy


class LoopPredictionStrategy(BasePredictionStrategy):
    """Concrete Strategy: iterates through a dictionary of models,

    fits each model using the training data, predicts on the test data,
    and stores the results in a prediction dictionary.
    """

    def obtain_predictions(self, models, test_data) :
        predictions = {}



        for (dataset_name, model_name), model_instance in models.items() :

            predictions_key = (dataset_name, model_name)
            test_predictors = test_data[dataset_name]["predictors"]

            if predictions_key not in predictions :
                predictions[predictions_key] = {}
            y_pred = model_instance.predict(test_predictors)
            predictions[predictions_key] = y_pred




        return predictions
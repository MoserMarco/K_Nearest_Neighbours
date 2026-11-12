from Strategies.EvaluationStrategies.BaseEvaluationStrategy import BaseEvaluationStrategy
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Accuracy Strategy
class AccuracyStrategy(BaseEvaluationStrategy):
  """Computes classification accuracy."""

  def compute(self, test_datasets, predictions):
    results = {}


    for (dataset_key, model_name), y_pred in predictions.items():
      y_true = test_datasets[dataset_key]["targets"]
      acc = accuracy_score(y_true, y_pred)
      results[(dataset_key, model_name)] = acc


    return results


# 2. Test Error Strategy
class ErrorStrategy(BaseEvaluationStrategy):
  """Computes the test error (1 - accuracy)."""



  def compute(self, test_datasets, predictions):
    results = {}

    for (dataset_key, model_name), y_pred in predictions.items():
      y_true = test_datasets[dataset_key]["targets"]
      error = 1.0 - accuracy_score(y_true, y_pred)
      results[(dataset_key, model_name)] = error

    return results


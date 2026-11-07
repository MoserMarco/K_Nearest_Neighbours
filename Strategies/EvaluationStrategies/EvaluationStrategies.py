from Strategies.EvaluationStrategies.BaseEvaluationStrategy import BaseEvaluationStrategy
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Accuracy Strategy (La tua originale)
class AccuracyStrategy(BaseEvaluationStrategy):
  """Computes classification accuracy."""

  def compute(self, test_datasets, predictions):
    print("Computing Accuracy...")
    results = {}
    for dataset_key, test_data in test_datasets.items():
      results[dataset_key] = []
      y_true = test_data["targets"]
      model_preds = predictions.get(dataset_key, {})
      for model_name, y_pred in model_preds.items():
        acc = accuracy_score(y_true, y_pred)
        results[dataset_key].append(acc)
    return results


# 2. Test Error Strategy (Complementare dell'accuratezza: 1 - accuracy)
class TestErrorStrategy(BaseEvaluationStrategy):
  """Computes the test error (1 - accuracy)."""

  def compute(self, test_datasets, predictions):
    print("Computing Test Error...")
    results = {}
    for dataset_key, test_data in test_datasets.items():
      results[dataset_key] = []
      y_true = test_data["targets"]
      model_preds = predictions.get(dataset_key, {})
      for model_name, y_pred in model_preds.items():
        acc = accuracy_score(y_true, y_pred)
        error = 1.0 - acc
        results[dataset_key].append(error)
    return results


# 3. Correct Predictions Count Strategy
class CorrectCountStrategy(BaseEvaluationStrategy):
  """Computes the absolute number of correct predictions."""

  def compute(self, test_datasets, predictions):
    print("Computing Number of Correct Predictions...")
    results = {}
    for dataset_key, test_data in test_datasets.items():
      results[dataset_key] = []
      y_true = test_data["targets"]
      model_preds = predictions.get(dataset_key, {})
      for model_name, y_pred in model_preds.items():

        correct = sum(y_true == y_pred)
        results[dataset_key].append(int(correct))
    return results


# 4. Incorrect Predictions Count Strategy
class IncorrectCountStrategy(BaseEvaluationStrategy):
  """Computes the absolute number of incorrect predictions."""

  def compute(self, test_datasets, predictions):
    print("Computing Number of Incorrect Predictions...")
    results = {}
    for dataset_key, test_data in test_datasets.items():
      results[dataset_key] = []
      y_true = test_data["targets"]
      model_preds = predictions.get(dataset_key, {})
      for model_name, y_pred in model_preds.items():
        incorrect = sum(y_true != y_pred)
        results[dataset_key].append(int(incorrect))
    return results


# 5. Precision Strategy
class PrecisionStrategy(BaseEvaluationStrategy):
  """Computes classification precision."""

  def compute(self, test_datasets, predictions):
    print("Computing Precision...")
    results = {}
    for dataset_key, test_data in test_datasets.items():
      results[dataset_key] = []
      y_true = test_data["targets"]
      model_preds = predictions.get(dataset_key, {})
      for model_name, y_pred in model_preds.items():

        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        results[dataset_key].append(prec)
    return results


# 6. Recall Strategy
class RecallStrategy(BaseEvaluationStrategy):
  """Computes classification recall."""

  def compute(self, test_datasets, predictions):
    print("Computing Recall...")
    results = {}
    for dataset_key, test_data in test_datasets.items():
      results[dataset_key] = []
      y_true = test_data["targets"]
      model_preds = predictions.get(dataset_key, {})
      for model_name, y_pred in model_preds.items():
        rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
        results[dataset_key].append(rec)
    return results


# 7. F1-Score Strategy
class F1ScoreStrategy(BaseEvaluationStrategy):
  """Computes classification F1-Score."""

  def compute(self, test_datasets, predictions):
    print("Computing F1-Score...")
    results = {}
    for dataset_key, test_data in test_datasets.items():
      results[dataset_key] = []
      y_true = test_data["targets"]
      model_preds = predictions.get(dataset_key, {})
      for model_name, y_pred in model_preds.items():
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        results[dataset_key].append(f1)
    return results
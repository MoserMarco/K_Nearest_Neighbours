from Strategies.EvaluationStrategies.BaseEvaluationStrategy import BaseEvaluationStrategy
from sklearn.metrics import accuracy_score

class AccuracyStrategy(BaseEvaluationStrategy):
  """Concrete Strategy: computes classification accuracy

  when y_true and y_pred are dictionaries containing arrays.
  Returns a dictionary with the metric label and the list of computed accuracies.
  """

  def compute(self,  y_true, y_pred):
    accuracies = []
    print(y_true)

    for key in y_pred:




      acc = accuracy_score(y_true['targets'], y_pred[key])
      accuracies.append(acc)

    return {"Accuracy": accuracies}
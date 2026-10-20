import numpy as np

def evaluate_model(model, X_test, Y_test):
    predicotrs = model.predict(X_test)
    accuracy = np.sum(predicotrs == Y_test)/Y_test.shape[0]
    return accuracy

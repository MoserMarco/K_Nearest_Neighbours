import numpy as np

def evaluate_model(  Y_test,Y_predict):

    accuracy = np.sum(Y_test == Y_predict)/Y_test.shape[0]
    return accuracy

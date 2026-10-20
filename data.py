
from sklearn.datasets import fetch_openml


def load_MINIST():
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X , Y = mnist.data , mnist.target
    # total data 70 000
    #X[i] is an image of 28x28. value from 0 to 255
    #Y[i] is char from '0' to '9'

    Y = Y.astype(int)
    X = (X > 127).astype(int)  #?????
    return X, Y

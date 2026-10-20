from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

from KNearestNeighbours import KNearestNeighbors
from data import load_MINIST
from evaluate import evaluate_model

NUMBEROFNEIGHBORS = 10
if __name__ == '__main__':
    X,Y = load_MINIST()
    UsePCA = True
    percentageTraning = 0.99
    trainingSetSize = int(X.shape[0]*percentageTraning)
    testSetSize = int(X.shape[0] * (1- percentageTraning))


    trainingSetPredictors = X[:trainingSetSize]
    trainingSetLabels = Y[:trainingSetSize]

    testSetPredictors = X[-testSetSize:]
    testSetLabels = Y[-testSetSize:]
    print("Size of training set: " + str(trainingSetPredictors.shape))
    print("Size of test set:" + str(testSetPredictors.shape))
   
    if(UsePCA):
        print("Using PCA")
        n_components = 50
        pca = PCA(n_components=n_components)


        trainingSetPredictors_reduced = pca.fit_transform(trainingSetPredictors)


        testSetPredictors_reduced = pca.transform(testSetPredictors)


        print("Current training : "+ str(trainingSetPredictors_reduced.shape))

        print("Current   test: " + str(testSetPredictors_reduced.shape))

        model = KNearestNeighbors(trainingSetPredictors_reduced,trainingSetLabels,NUMBEROFNEIGHBORS)
        model.fit()
        accuracy = evaluate_model(model,testSetPredictors_reduced,testSetLabels)
    else:
        model = KNearestNeighbors(trainingSetPredictors,trainingSetLabels,NUMBEROFNEIGHBORS)
        model.fit()
        accuracy = evaluate_model(model,testSetPredictors,testSetLabels)
    print("Accuracy: {}".format(accuracy))

from sklearn.model_selection import train_test_split
from Data.MNISTDataset import MNISTDataset
from KNearestNeighbours.KNearestNeighbours import KNearestNeighbors
from Experiments.evaluate import evaluate_model

NUMBEROFNEIGHBORS = 5
if __name__ == '__main__':
    fullDataset = MNISTDataset.load_from_openml()
    subDataset = fullDataset.get_subset(0,2000)
    X_train, X_test, Y_train, Y_test = train_test_split(
        subDataset.X, subDataset.y, test_size=0.2, random_state=42
    )
    knn = KNearestNeighbors(k=NUMBEROFNEIGHBORS)
    knn.fit(X_train, Y_train)

    Y_pred = knn.predict(X_test)
    accuracy = evaluate_model(Y_pred, Y_test)
    print(accuracy)
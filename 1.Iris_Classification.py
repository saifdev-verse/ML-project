import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split #used to seperate data in train and test
from sklearn import svm
from sklearn.metrics import accuracy_score


iris = datasets.load_iris()
#split it in features and labels
x = iris.data
y = iris.target

classes = ['Iris Setosa','Iris Versicolour','Iris Virginica']

#print(x.shape)
#print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2)

model = svm.SVC()
model.fit(x_train,y_train)

print(model)

predictions = model.predict(x_test)
acc = accuracy_score(y_test, predictions)

print('predictions: ',predictions)
print('actual: ',y_test)
print('accuracy: ',acc)
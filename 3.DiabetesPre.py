import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

Ddata = pd.read_csv('./diabetes.csv')

#print(Ddata.shape)

#print(Ddata.describe()) #statistical measure of data like mean,mode,deviation

#print(Ddata['Outcome'].value_counts()) #counts which are 0 and 1

x = Ddata.drop(columns = 'Outcome', axis = 1)
y = Ddata['Outcome']

#data standaedization

scaler = StandardScaler()
scaler.fit(x)

standardized_data = scaler.transform(x)

x = standardized_data

#
x_train,x_test,y_train,y_test = train_test_split(x,y, test_size = 0.2,stratify=y, random_state=2)

classifier = svm.SVC(kernel='linear')

classifier.fit(x_train,y_train)

#accuracy on traning data
train_prediction = classifier.predict(x_train)
train_acc = accuracy_score(train_prediction, y_train)

#accuracy on testing data
test_prediction = classifier.predict(x_test)
test_acc = accuracy_score(test_prediction, y_test)

print(train_acc)
print(test_acc)

#making predictive system

inputdata = (3,74,68,28,45,29.7,0.293,23)
#change this into a array
inputdata_array = np.asarray(inputdata)

#reshape the array as we are predicting for one instance
inputdata_reshape = inputdata_array.reshape(1,-1)

# standardize the input data
stddata = scaler.transform(inputdata_reshape)

prediction = classifier.predict(stddata)
print(prediction)

if (prediction[0] == 0):
    print('The person is not diabetic')
else:
    print('The person is diabetic')
import numpy as np
import pandas as pd
from sklearn import neighbors, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

columns = "buying","maint","doors","persons","lug_boot","safety","class"
data = pd.read_csv('car.data',names=columns)
#OR
#data = pd.read_csv('car.data',names=["buying","maint","doors","persons","lug_boot","safety","class"])

#creating labels,features and we will be using only buying,maint,safety as features and class as label

x = data[[
    'buying',
    'maint',
    'safety'
]].values
y = data[['class']]

#print(x,y)

#we cannot feed strings to our ML model
#convert data into int
#1.using LabelEncoder
Le = LabelEncoder()
for i in range(len(x[0])):
    x[:, i] = Le.fit_transform(x[:, i])

#print(x)
#2.manual
lable_mapping = {
    'unacc':0,
    'acc':1,
    'good':2,
    'vgood':3
}
y['class'] = y['class'].map(lable_mapping)
y = np.array(y)
#print(y)

#creating model
knn = neighbors.KNeighborsClassifier(n_neighbors=25,weights='uniform')

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2)

knn.fit(x_train,y_train) #this functions trains the model

prediction = knn.predict(x_test) #predictions of the test sample

accuracy = metrics.accuracy_score(y_test, prediction)

print("predictions: ", prediction)
print("accuracy: ", accuracy)

#checking a single value
a = 30
print('actual value: ',y[a])
print('predicted value: ', knn.predict(x)[a])
import numpy as np 
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import nltk

fake = pd.read_csv('./fake_or_real_news.csv')


lable_mapping = {
    'FAKE':0,
    'REAL':1
}
fake['label'] = fake['label'].map(lable_mapping)
#fake = np.array(fake)

x = fake.drop(columns=['label','Unnamed: 0','text'],axis=1)
y = fake['label']

#stemming
# it is a process of reducing a word to its Root word
#eg: actor,actress,actin --> act
portstem = PorterStemmer()

def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]',' ',content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [portstem.stem(word) for word in stemmed_content if not word in stopwords.words('english')]
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content

fake['title'] = fake['title'].apply(stemming)

x = fake['title'].values
y = fake['label'].values


#converting text into numerical data
vectorizer = TfidfVectorizer()
vectorizer.fit(x)

x = vectorizer.transform(x)

#split data
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,stratify=y,random_state=2)

#trainig model
model = LogisticRegression()
model.fit(x_train,y_train)

##evaluation
#training data
x_train_pre = model.predict(x_train)
data_acc = accuracy_score(x_train_pre,y_train)

print("train-acc: ",data_acc)

#testing data
x_test_pre = model.predict(x_test)
test_acc = accuracy_score(x_test_pre,y_test)

print("test-acc: ",test_acc)

#predictig system
x_new = x_test[6]
prediction = model.predict(x_new)
print(prediction)

if (prediction[0]==0):
    print('news is real')
else:
    print('new is fake')

print(y_test[6])
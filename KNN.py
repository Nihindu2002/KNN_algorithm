import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils import shuffle
import numpy as np
import pandas as pd
from sklearn import linear_model, preprocessing

data = pd.read_csv('car.data')
print(data.head())

le = preprocessing.LabelEncoder()

#entier columns turn in to the list
buying =le.fit_transform(list(data["buying"]))
maint =le.fit_transform(list(data["maint"]))
door =le.fit_transform(list(data["door"]))
persons =le.fit_transform(list(data["persons"]))
lug_boot =le.fit_transform(list(data["lug_boot"]))
safety =le.fit_transform(list(data["safety"]))
cls =le.fit_transform(list(data["class"]))


predict = "class"

X =list(zip(buying, maint, door, persons, lug_boot, safety))
y = list(cls)

X_train,X_test,y_train,y_test = sklearn.model_selection.train_test_split(X,y,test_size=0.1)

print(X_train,y_test)

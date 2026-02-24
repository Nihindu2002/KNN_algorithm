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

#create classifier
model = KNeighborsClassifier(n_neighbors = 9)

model.fit(X_train,y_train)
acc= model.score(X_test,y_test)
print(acc)

#predict the data
predicted =model.predict(X_test)

names=["unacc","acc","good","vgood"]

for x in range(len(X_test)):
    print("predicted: ",names[predicted[x]], "Data: ",X_test[x],"Actual: ",names[y_test[x]])
    #distance
    n =model.kneighbors([X_test[x]],9,True)
    print("N: ",n)



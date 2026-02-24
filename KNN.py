import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils import shuffle
import numpy as np
import pandas as pd
from sklearn import linear_model, preprocessing

data = pd.read_csv('car.data')
print(data.head())


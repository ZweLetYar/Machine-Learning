#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 09:31:11 2026

@author: zwe-let-yar
"""
"""
    distance နဲ့သွား
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier #Regression အတွက်ဆို KNeighborsRegressor ကိုသုံး
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

#_________data preparation___________

df = pd.read_csv('knn_realistic_dataset.csv')

#print(df.tail())
x = df[['height_cm','weight_kg']]
y = df['class']

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

#____________Model training__________

model = KNeighborsClassifier(n_neighbors=3,p = 2) 
#p=1 Manhattan Distance
#p=2 Euclidean Distance
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

# print("actual",y_test.values)
# print("predict", y_pred)

# Accuracy
accuracy = accuracy_score(y_test,y_pred)
print(accuracy)

#_________Graph_________

for label in y.unique():
    plt.scatter(
        x[y==label]['height_cm'],
        x[y==label]['weight_kg'],
        label = label
        )
    
plt.xlabel('Height (cm)')
plt.ylabel('Weight (kg)')
plt.title('KNN Classification Dataset')

plt.legend()
plt.grid()
plt.show()
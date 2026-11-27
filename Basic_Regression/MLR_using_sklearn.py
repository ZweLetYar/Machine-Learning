#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 14:35:19 2026

@author: zwe-let-yar
"""

import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

x = np.array([
    [100, 3, 5],
    [120, 4, 3],
    [80,  2, 8],
    [150, 5, 2],
    [90,  3, 6]
])

y = np.array([265, 317, 211, 354, 248])

#model create
model = LinearRegression()
#model train
model.fit(x,y)


x1 = float(input("House Size: "))
x2 = float(input("Bedrooms: "))
x3 = float(input("House Age: "))

user_input = [[x1, x2, x3]]

# Training Data Prediction
train_pred = model.predict(x)
pred = model.predict(user_input) #sklearn က input ကို 2D ပုံစံ နဲ့မျှော်လင့်တာ

print(f"Coefficient = {model.coef_}")
print(f"Intercept = {model.intercept_}")
print(f"prediction = {pred}")



# Graph
# MLR ဆိုတော့ regression line ဆွဲလို့မရလို့
plt.scatter(y, train_pred, color='blue', label='Training Prediction')

plt.scatter(y, y, color='green', label='Actual Price')

plt.scatter(pred, pred, color='red', label='User Prediction')

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Multiple Linear Regression")

plt.legend()
plt.grid(True)
plt.show()
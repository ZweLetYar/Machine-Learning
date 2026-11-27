# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

#training Data
x = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]]) #sklearn က input ကို 2D ပုံစံ နဲ့မျှော်လင့်တာ
y = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19, 21])

#create model
model = LinearRegression()

#training model
model.fit(x, y)

user_input = float(input("enter a value of x : "))

pred = model.predict([[user_input]]) #sklearn က input ကို 2D ပုံစံ နဲ့မျှော်လင့်တာ

print(f"Coefficient = {model.coef_}")
print(f"Intercept = {model.intercept_}")
print(f"prediction = {pred}")

# Graph
plt.scatter(x, y, color='blue', label='Training Data')

plt.plot(x, model.predict(x), color='red', label='Regression Line')

plt.scatter(user_input, pred, color='green', label='Prediction')

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Linear Regression')

plt.legend()
plt.grid(True)
plt.show()
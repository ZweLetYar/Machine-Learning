#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 15:27:33 2026

@author: zwe-let-yar
"""


"""
Polynomial Degree
Degree 1

y = b₀ + b₁x

Straight line


Degree 2

y = b₀ + b₁x + b₂x²

Quadratic curve


Degree 3

y = b₀ + b₁x + b₂x² + b₃x³

Cubic curve


Degree 4

y = b₀ + b₁x + b₂x² + b₃x³ + b₄x⁴

More flexible curve

Degree မြင့်လေလေ Model က ပိုမိုရှုပ်ထွေးတဲ့ Curve တွေကို Fit လုပ်နိုင်လေလေ ဖြစ်ပါတယ်။ 
ဒါပေမဲ့ Degree အရမ်းမြင့်သွားရင် Overfitting ဖြစ်နိုင်ပါတယ်။
"""

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

x = np.array([1,2,3,4,5]).reshape(-1,1)  #x = np.array([[1],[2],[3],[4],[5]]) နဲ့ တူတူပဲ
y = np.array([7, 16, 29, 46, 67])

# Generate Polynomial Features
poly = PolynomialFeatures(degree=2)
poly_x = poly.fit_transform(x)

# model create
model = LinearRegression()

# model train
model.fit(poly_x,y)

user_input = float(input("enter a value of x : "))

pred = model.predict(poly.transform([[user_input]])) #sklearn က input ကို 2D ပုံစံ နဲ့မျှော်လင့်တာ

print(f"Coefficient = {model.coef_}")
print(f"Intercept = {model.intercept_}")
print(f"prediction = {pred}")

# Draw Graph
plt.scatter(x, y, color = 'blue', label = 'trainging data')
plt.plot(x, model.predict(poly.transform(x)), color = 'red', label = 'Regression Line')
plt.scatter(user_input,pred, color = 'green', label = 'predicton')

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Polynomial Regression')

plt.legend()
plt.grid()
plt.show
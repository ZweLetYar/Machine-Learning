#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 16:31:45 2026

@author: zwe-let-yar
"""

import numpy as np

#training Data
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19, 21])


x_mean = np.mean(x)
y_mean = np.mean(y)


numerator = np.sum((x-x_mean)*(y-y_mean))
denominator = np.sum((x-x_mean)**2)

coef_b1 = numerator / denominator
intercept_b0 = y_mean - (coef_b1*x_mean)

def linearRegression(x_user):
    return intercept_b0 + (coef_b1 * x_user)


x_user = float(input("Enter the value of x : "))

print(f"Coefficient = {coef_b1}")
print(f"Intercept = {intercept_b0}")
print(f"prediction = {linearRegression(x_user)}")
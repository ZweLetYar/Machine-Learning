#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 23:16:53 2026

@author: zwe-let-yar
"""
"""
    Logistic Regression က neural network ရဲ့ single neuron (Percepton) နဲ့ ဆင်တူပါတယ်
    z = b + w1x1 + w2x2 + ..... + wnxn
    y^ = sigmoid(z)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

#__________Data Preparatoin___________
# Read CSV
df = pd.read_csv('student_data.csv')

# print(df.head())
# print(df.tail())
# print(df.info())

x = df[["Study_Hours", "Attendance", "Previous_Score"]]
y = df["Result"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)
# random_state => 	Random ခွဲတဲ့ရလဒ် တူညီနေစေဖို့ 
# Douglas Adams ရဲ့ The Hitchhiker's Guide to the Galaxy ဆိုတဲ့ Science Fiction ဝတ္ထုထဲမှာ 42 ကို "The Answer to the Ultimate Question of Life, the Universe, and Everything" လို့ ဖော်ပြခဲ့ပါတယ်။
# ဒါကြောင့် Programmer တွေကြားမှာ 42 ကို ဥပမာအနေနဲ့ အသုံးများလာတာပါ။
# stratify => Class အချိုးအစားကို ထိန်းထားဖို့

# print(x_train)
# print(x_test)

# print(y_train)
# print(y_test)

#__________Model Training___________

model = LogisticRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

# print(f'predicted output : {y_pred}')
# print(f'actual output : {y_test.values}')

#__________Calculating Accuracy___________
accuracy = accuracy_score(y_test,y_pred)
print("accuracy: ", accuracy)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))
#____________Graph_______________________

plt.scatter(x_test['Study_Hours'],y_test, label = 'Actual' , marker = 'o')
plt.scatter(x_test['Study_Hours'] , y_pred , label = 'Predicted', marker = 'x')

plt.xlabel("Study Hours")
plt.ylabel("Result (0 = Fail, 1 = Pass)")
plt.title("Actual vs Predicted")
plt.legend()
plt.grid()
plt.show()





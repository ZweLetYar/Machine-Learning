#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 10:48:44 2026

@author: zwe-let-yar
"""

"""
Naive Bayes အမျိုးအစားများ
Algorithm	အသုံးပြုပုံ
GaussianNB	=>   Continuous numerical data
MultinomialNB => 	Text classification, word counts
BernoulliNB =>	 Binary features (0/1)
CategoricalNB => 	Categorical features

****Feature ေတွ independent ဖြစ်မှရမယ် *****
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

df = pd.read_csv('01_gaussian_nb_continuous.csv')

x = df[['age','monthly_income','debt_ratio']]  # x = df.drop("loan_risk", axis=1) လည်းရတယ်
y = df['loan_risk']

x_train, x_test, y_train, y_test = train_test_split(x,y,random_state=42,test_size=0.3,stratify=y)

model = GaussianNB()

model.fit(x_train,y_train)

y_pred = model.predict(x_test)
print(df)
print(y_test.values)
print(y_pred)

accuracy = accuracy_score(y_test,y_pred)

print(accuracy)

#****ဘာလို့ accuracy မကောင်းတာလဲ ရှာဖို့လို*****

for label in y.unique():
    plt.scatter(
        x[y == label]['age'],
        x[y == label]['monthly_income'],
        label=f'Loan risk : {label}',
        )


plt.xlabel('Age')
plt.ylabel('Monthly Income')
plt.title('Gaussian Navie Bayes Classifier')

plt.legend()
plt.grid()
plt.show()











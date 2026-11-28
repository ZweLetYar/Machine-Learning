#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 10:00:41 2026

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
'''
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder 
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

df = pd.read_csv('04_categorical_nb_encoded.csv')
print(df.head())
x = df.drop('play_outside', axis=1)
y = df['play_outside']

# Encode Input Features
encoder = OrdinalEncoder()
encoded_x = encoder.fit_transform(x)

# Encode Target Class
label_encoder = LabelEncoder()
encoded_y = label_encoder.fit_transform(y)

# Data Spiliting
train_x, test_x, train_y, test_y = train_test_split(encoded_x, encoded_y, test_size=0.3 , random_state=42, stratify=encoded_y)

# model Create
model = CategoricalNB()

# model training
model.fit(train_x,train_y)

pred_y = model.predict(test_x)

# Accuracy
accuracy = accuracy_score(test_y,pred_y)
print(f'Accuracy : {accuracy * 100}')


# Graph
plt.plot(test_y, marker='o', label='Actual (test_y)')
plt.plot(pred_y, marker='x', label='Predicted (pred_y)')

plt.xlabel('Test Sample')
plt.ylabel('Class')
plt.title('Actual vs Predicted')
plt.yticks([0, 1], ['No', 'Yes'])
plt.legend()
plt.grid()
plt.show()
'''






#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Categorical Naive Bayes
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

# Read Dataset
df = pd.read_csv('04_categorical_nb_encoded.csv')

print(df.head())

x = df.drop('play_outside', axis=1)
y = df['play_outside']

# Encode Target Class
label_encoder = LabelEncoder()
encoded_y = label_encoder.fit_transform(y)

# Data Splitting
train_x, test_x, train_y, test_y = train_test_split(
    x,
    encoded_y,
    test_size=0.2,
    random_state=42,
    stratify=encoded_y
)

# Create Pipeline
pipeline = Pipeline([
    ('encoder', OrdinalEncoder(dtype=int)),
    ('model', CategoricalNB())
])

# Hyperparameter Tuning
param_grid = {
    'model__alpha': [0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='accuracy'
)

# Model Training
grid.fit(train_x, train_y)

# Best Model
model = grid.best_estimator_

print("\nBest Parameters:", grid.best_params_)
print("Best CV Accuracy:", grid.best_score_ * 100)

# Prediction
pred_y = model.predict(test_x)

# Accuracy
accuracy = accuracy_score(test_y, pred_y)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

# Classification Report
print("\nClassification Report:")
print(classification_report(
    test_y,
    pred_y,
    target_names=label_encoder.classes_
))

# Actual vs Predicted Graph
plt.figure(figsize=(10, 5))

plt.plot(test_y, marker='o', label='Actual')
plt.plot(pred_y, marker='x', label='Predicted')

plt.xlabel('Test Sample')
plt.ylabel('Class')
plt.title('Actual vs Predicted')
plt.yticks([0, 1], label_encoder.classes_)
plt.legend()
plt.grid()
plt.show()

# Confusion Matrix
cm = confusion_matrix(test_y, pred_y)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_
)

display.plot(cmap='Blues')
plt.title('CategoricalNB Confusion Matrix')
plt.show()













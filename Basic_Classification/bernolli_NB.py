#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 16:36:59 2026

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


fit_transform() = Data ကို လေ့လာပြီး ပြောင်းလဲပေးတယ်။
transform() = အရင်လေ့လာထားတဲ့အရာကို အသုံးပြုပြီး Data ကို ပြောင်းလဲပေးတယ်။

data split အရင်လုပ်ပြီးမှ train , test ကို ခွဲပြီး fit_transform , transform လုပ်တာပ်ိုကောင်း
"""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load CSV Dataset
df = pd.read_csv('02_multinomial_nb_word_counts.csv')

# Seperate feature and Target
x = df['message']
y = df['label']

# Convert text to Numerical Feature
vectorizer = CountVectorizer(binary=True) # Multinomial နဲ့ ဒါပဲကွာ
#သတိထားရန်: binary=True က Word Count ကို 0/1 အဖြစ် ပြောင်းပေးတာပါ။ Word တစ်ခုက Message ထဲမှာ ဘယ်နှစ်ကြိမ်ပါလဲဆိုတာကို ထည့်မတွက်တော့ပါဘူး။
x = vectorizer.fit_transform(x) # spare matrix ထုတ်ပေးတယ်
print(x)
# for index, word in enumerate(vectorizer.get_feature_names_out()):
#   print(index,' : ',word)

x_train, x_test, y_train, y_test = train_test_split(x,y, random_state=42, test_size=0.2, stratify=y)

model = BernoulliNB()
model.fit(x_train,y_train)

y_pred = model.predict(x_test)
#print(y_pred)

accuracy = accuracy_score(y_test,y_pred)
print(f'accuracy:{accuracy}')

#-----------------------------------------------


user_input = input("Enter e-mail message :")

user_x = vectorizer.transform([user_input]) # list ပုံစံဝင်မှရ
#print(user_x)

predicted_answer = model.predict(user_x)
#print(predicted_answer)

if(predicted_answer[0] == 'spam'):
    print('spam')
else:
    print('not spam')
    
#------------------------------------------------

probability = model.predict_proba(user_x)[0]

plt.bar(
    model.classes_,
    probability
)

plt.title('Spam / Ham Prediction Probability')
plt.xlabel('Class')
plt.ylabel('Probability')
plt.ylim(0, 1)
plt.show()
    


#------------------------------------------------
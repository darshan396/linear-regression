import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

model = LinearRegression()


data = pd.read_csv('Housing.csv')
data = data.drop(columns=['hotwaterheating' , 'airconditioning'])

data['mainroad'] = data['mainroad'].map({'yes': 1, 'no': 0})
data['guestroom'] = data['guestroom'].map({'yes': 1, 'no': 0})
data['basement'] = data['basement'].map({'yes': 1, 'no': 0})
data['prefarea'] = data['prefarea'].map({'yes': 1, 'no': 0})
data = pd.get_dummies(data, columns=['furnishingstatus'], dtype=int)

area_mean = np.mean(data['area'])
area_std = np.std(data['area'])

bedroom_mean = np.mean(data['bedrooms'])
bedroom_std = np.std(data['bedrooms'])

stories_mean = np.mean(data['stories'])
stories_std = np.std(data['stories'])

parking_mean = np.mean(data['parking'])
parking_std = np.std(data['parking'])

bathroom_mean = np.mean(data['bathrooms'])
bathroom_std = np.std(data['bathrooms'])

data['bathrooms'] = (data['bathrooms'] - bathroom_mean) / bathroom_std
data['area'] = (data['area'] - area_mean) / area_std
data['bedrooms'] = (data['bedrooms'] - bedroom_mean) / bedroom_std
data['stories'] = (data['stories'] -  stories_mean) / stories_std
data['parking'] = (data['parking'] - parking_mean) / parking_std
y = data['price']
X = data.drop(columns=['price'])

X_train, X_test, y_train, y_test  = train_test_split(X, y, test_size=0.2, random_state=42)
def cost_function(X,y,w,b):
    m = len(y)
    pred = X @ w + b
    e = pred - y
    return (1/(2*m)) * (e.T @ e)

def gradient_function(X,y,w,b):
    m = len(y)
    pred = X @ w + b
    e = pred - y
    dc_dw = (1/m) * (X.T @ e)
    dc_db = (1/m) * np.sum(e)

    return dc_dw, dc_db

def gradient_descent_function(X, y , alpha, iterations):
    m,n = X.shape
    w = np.zeros(n)
    b = 0

    for i in range(iterations):
        dc_dw, dc_db = gradient_function(X, y, w, b)
        w = w - (alpha * dc_dw)
        b = b - (alpha * dc_db)
        print(f"Iteration{i} : Cost Function {cost_function(X,y,w,b)}")


    return w, b

alpha = 0.001
iterations = 50000
final_w, final_b  = gradient_descent_function(X_train, y_train,alpha,iterations)
print(f"Final_w = {final_w} : Final_b = {final_b}")

y_pred = X_test @ final_w + final_b

ss_res = np.sum((y_test - y_pred) ** 2)
ss_total = np.sum((y_test - np.mean(y_test)) ** 2)

r2 = 1 - (ss_res/ss_total)
print(f"Value of R^2 = {r2}")

print("====Sklearn model====")
model.fit(X_train, y_train)
print(model.score(X_test,y_test))
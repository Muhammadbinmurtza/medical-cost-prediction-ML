import pandas as pd
import numpy as np
import copy
import math

data = pd.read_csv("insurance.csv")

x = data['age'].values.astype(float)
y = data['charges'].values.astype(float)
x_mean, x_std = x.mean(), x.std()
x_train = (x - x_mean) / x_std
y_mean, y_std = y.mean(), y.std()
y_train = (y - y_mean) / y_std

m = len(x_train)

def compute_cost(x,y,w,b):
    cost = 0
    for i in range(m):
        prediction = w*x[i] + b
        cost += (prediction - y[i]) ** 2
    cost = cost/(2*m)
    return cost

initial_w = 0
initial_b = 0

result = compute_cost(x_train,y_train,initial_w,initial_b)
print(result)

def compute_gradient(x,y,w,b):
    dj_dw = 0
    dj_db = 0

    for i in range(m):
        error = (w * x[i] + b) - y[i]
        dj_dw += error * x[i]
        dj_db += error
    
    dj_dw = dj_dw/m
    dj_db = dj_db/m
    
    return dj_dw, dj_db

initial_w = 0
initial_b = 0

tmp_dj_dw , tmp_dj_db = compute_gradient(x_train,y_train,initial_w,initial_b)
print(tmp_dj_dw,tmp_dj_db)


def gradient_descent(x, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters):
    J_history = []
    w_history = []

    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x,y,w,b)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        if i<100000:
            cost = cost_function(x,y,w,b)
            J_history.append(cost)
        
        if i%math.ceil(num_iters/10) == 0:
            w_history.append(w)
            print(f"Iteration {i:4}: Cost {float(J_history[-1]):8.2f}   ")
        
    return w,b,J_history,w_history

initial_w = 0
initial_b = 0

iterations = 1500
alpha = 0.01

w,b,_,_ = gradient_descent(x_train,y_train,initial_w,initial_b,compute_cost,compute_gradient,alpha,iterations)
print("w,b found by gradient descent are:" , w, b)

predicted = w * x_train + b

predicted_real = predicted * y_std + y_mean
print(predicted_real)
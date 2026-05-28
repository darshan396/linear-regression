import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv('data.csv')
x_train = np.array(data["Years"].values)
y_train = np.array(data["Salary"].values)

def cost_function(x,y,m,b):
    n = len(x)
    cost_sum = 0

    for i in range(n):
        f = (m * x[i]) + b 
        cost =  (f - y[i]) ** 2
        cost_sum += cost

    total_cost = (1/(2*n)) * cost_sum
    return total_cost

def gradient_function(x,y,m,b):
    dc_dm = 0
    dc_db = 0
    n = len(x)
    for i in range(n):
        f = (m * x[i]) + b
        dc_dm += x[i] * (f - y[i])
        dc_db += f - y[i]

    dc_dm = (1/n) * dc_dm
    dc_db = (1/n) * dc_db

    return dc_dm, dc_db

def gradient_descent_function(x,y,alpha,iterations):
    m = 0
    b = 0

    for i in range(iterations):
        dc_dm, dc_db = gradient_function(x,y,m,b)
        m = m - (alpha * dc_dm)
        b = b - (alpha * dc_db)

        print(f"Iteration{i} : Cost Function {cost_function(x,y,m,b)}")

    return m , b
  
learning_rate = 0.001
iterations = 100000

final_m,final_b = gradient_descent_function(x_train,y_train,learning_rate,iterations)
print(f"final_m = {final_m:.4f} : final_b = {final_b:.4f}")

plt.scatter(x_train,y_train,label="Data points")
x_values = np.linspace(min(x_train), max(x_train),100)
y_values = final_m * x_values + final_b
plt.plot(x_values, y_values, color="red", label="Regression Line")
plt.xlabel("Years")
plt.ylabel("Salary")    
plt.legend()
plt.grid()
plt.show()
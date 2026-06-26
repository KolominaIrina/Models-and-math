import numpy as np
import matplotlib.pyplot as plt

def logistic(x, lam):
    return lam * x * (1 - x)

lam_vals = np.linspace(2.5, 4, 1000)
n_transient = 500
n_plot = 100

plt.figure(figsize=(10,6))
for lam in lam_vals:
    x = 0.5  
    for i in range(n_transient):
        x = logistic(x, lam)
    for i in range(n_plot):
        x = logistic(x, lam)
        plt.plot(lam, x, ',k', alpha=0.5)  

plt.xlabel('λ'); plt.ylabel('x')
plt.show()
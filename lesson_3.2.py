import matplotlib.pyplot as plt

def logistic(x, lam):
    return lam * x * (1 - x)

lam = 3.9
x0 = 0.2
x0_pert = 0.200001
steps = 50

x1 = [x0]
x2 = [x0_pert]
for i in range(steps):
    x1.append(logistic(x1[-1], lam))
    x2.append(logistic(x2[-1], lam))

plt.plot(x1, label='x0 = 0.2')
plt.plot(x2, label='x0 = 0.200001')
plt.legend()
plt.xlabel('n')
plt.ylabel('x_n')
plt.title(f'λ = {lam}')
plt.show()
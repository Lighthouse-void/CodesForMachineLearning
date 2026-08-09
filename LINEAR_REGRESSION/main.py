import matplotlib.pyplot as plt
from data import make_linear_data
from model import init_params, predict
from train import train

# 1. 获取数据
X, y, true_w, true_b = make_linear_data(n_samples=100)

# 2. 初始化模型
w, b = init_params()

# 3. 训练
w, b, losses = train(X, y, w, b, lr=0.01, epochs=5000)

# 4. 画图
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.scatter(X, y, alpha=0.6)
plt.plot(X, w*X + b, 'r', linewidth=2)
plt.subplot(1,2,2)
plt.plot(losses)
plt.yscale('log')
plt.show()
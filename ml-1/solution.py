import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

print("1. Завантаження даних...")
df = pd.read_csv('train.csv')

# Етап 1: Вибір ознак
target = 'SalePrice'
selected_features = ['GrLivArea', 'GarageCars', 'TotalBsmtSF', 'OverallQual', 'YearBuilt']

X_raw = df[selected_features].copy()
y_raw = df[target].values.reshape(-1, 1)
X_raw = X_raw.fillna(X_raw.mean())

print("2. Розбиття вибірки (до масштабування, щоб уникнути Data Leakage)...")
X_train_val, X_test, y_train_val, y_test = train_test_split(X_raw, y_raw, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1765, random_state=42)

print("3. Масштабування (параметри рахуємо ТІЛЬКИ на трейні)...")
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train_scaled = (X_train - mean) / std
X_val_scaled = (X_val - mean) / std
X_test_scaled = (X_test - mean) / std

# Додаємо стовпчик одиниць для вільного члена (bias / intercept)
X_train_b = np.hstack([np.ones((X_train_scaled.shape[0], 1)), X_train_scaled.values])
X_val_b = np.hstack([np.ones((X_val_scaled.shape[0], 1)), X_val_scaled.values])
X_test_b = np.hstack([np.ones((X_test_scaled.shape[0], 1)), X_test_scaled.values])

print("4. Клас лінійної регресії та градієнтного спуску з нуля (на NumPy)...")
class LinearRegressionGD:
    def __init__(self):
        self.w = None
        self.cost_history = []
        
    def fit_minibatch(self, X, y, lr=0.05, epochs=100, batch_size=32):
        m, n = X.shape
        self.w = np.zeros((n, 1))
        self.cost_history = []
        
        for epoch in range(epochs):
            shuffled_indices = np.random.permutation(m)
            X_shuffled = X[shuffled_indices]
            y_shuffled = y[shuffled_indices]
            
            cost_epoch = 0
            for i in range(0, m, batch_size):
                xi = X_shuffled[i:i+batch_size]
                yi = y_shuffled[i:i+batch_size]
                b_current = xi.shape[0]
                
                y_pred = xi.dot(self.w)
                error = y_pred - yi
                cost_epoch += (1 / (2 * b_current)) * np.sum(error ** 2) * b_current
                
                grad = (1 / b_current) * xi.T.dot(error)
                self.w -= lr * grad
                
            self.cost_history.append(cost_epoch / m)

    def predict(self, X):
        return X.dot(self.w)

# Навчаємо модель Mini-batch GD
model_mb = LinearRegressionGD()
print("5. Навчання моделі (Mini-batch Gradient Descent)...")
model_mb.fit_minibatch(X_train_b, y_train, lr=0.05, epochs=100, batch_size=32)

# Оцінка якості R^2
def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

y_pred_train = model_mb.predict(X_train_b)
y_pred_test = model_mb.predict(X_test_b)

print(f"\n--- РЕЗУЛЬТАТИ ---")
print(f"R^2 Train: {r2_score(y_train, y_pred_train):.4f}")
print(f"R^2 Test: {r2_score(y_test, y_pred_test):.4f}")

# Побудова графіків (відкриється вікно з графіком)
plt.figure(figsize=(8, 5))
plt.plot(model_mb.cost_history, label='Mini-batch GD Loss')
plt.xlabel('Епохи')
plt.ylabel('Cost Function (MSE / 2)')
plt.title('Графік збіжності функції втрат')
plt.legend()
plt.grid(True)
plt.show()
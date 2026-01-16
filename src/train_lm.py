import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.preprocessing import StandardScaler
from mlp import MLP

np.random.seed(0)
N = 1000

voltage = np.random.uniform(11.5, 13.0, N)
current = np.random.uniform(0, 50, N)                 #evoluir para buscar dados em colunas .csv
temperature = np.random.uniform(-10, 40, N)
resistance = np.random.uniform(0.003, 0.02, N)

soh = (
    100
    - 20 * resistance / resistance.max()
    - 10 * (temperature > 35)
    - 0.05 * current
)
soh += np.random.normal(0, 1.5, N)
soh = np.clip(soh, 0, 100)

X = np.column_stack([voltage, current, temperature, resistance])
y = soh

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

mlp = MLP()

def residuals(params, X, y, model):
    model.set_parameters(params)
    y_pred = model.forward(X)
    return y_pred - y

result = least_squares(
    residuals,
    mlp.get_parameters(),
    args=(X_scaled, y, mlp),
    method="lm",
    max_nfev=500
)

mlp.set_parameters(result.x)

print("Treinamento concluído")
print("MSE:", np.mean(residuals(result.x, X_scaled, y, mlp)**2))

np.save("mlp_weights.npy", mlp.get_parameters())
np.save("scaler_mean.npy", scaler.mean_)
np.save("scaler_scale.npy", scaler.scale_)
print("------conteudo scaler mean------")
print(scaler.mean_)
print("------conteudo scaler scale------")
print(scaler.scale_)
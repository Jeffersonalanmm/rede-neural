import numpy as np
from mlp import MLP

mlp = MLP()
params = np.load("mlp_weights.npy")
mlp.set_parameters(params)

mean = np.load("scaler_mean.npy")
scale = np.load("scaler_scale.npy")

X_new = np.array([[12.4, 20.0, 25.0, 0.01]])
X_new = (X_new - mean) / scale

soh_pred = mlp.forward(X_new)
print(f"SoH estimado: {soh_pred:.2f} %")
print("\n\n\n")

w = np.load("mlp_weights.npy")

print("Shape:", w.shape)
print("Total de parâmetros:", w.size)
print("Primeiros 10 valores:", w[:10])

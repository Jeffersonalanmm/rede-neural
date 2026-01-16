import numpy as np #evoluir para usar frameworks como tensorflow

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1.0 - np.tanh(x) ** 2


class MLP:
    def __init__(self, input_size=4, hidden1=20, hidden2=10, output_size=1):
        rng = np.random.default_rng(42) #evoluir para usar valores salvos externamente

        self.W1 = rng.normal(0, 0.1, (input_size, hidden1))
        self.b1 = np.zeros(hidden1)

        self.W2 = rng.normal(0, 0.1, (hidden1, hidden2))
        self.b2 = np.zeros(hidden2)                                   

        self.W3 = rng.normal(0, 0.1, (hidden2, output_size))
        self.b3 = np.zeros(output_size)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = tanh(z1)

        z2 = a1 @ self.W2 + self.b2
        a2 = tanh(z2)

        y = a2 @ self.W3 + self.b3
        return y.squeeze()

    def get_parameters(self):
        return np.concatenate([
            self.W1.ravel(), self.b1,
            self.W2.ravel(), self.b2,
            self.W3.ravel(), self.b3
        ])

    def set_parameters(self, params):
        idx = 0

        s = self.W1.size
        self.W1 = params[idx:idx+s].reshape(self.W1.shape)
        idx += s

        s = self.b1.size
        self.b1 = params[idx:idx+s]
        idx += s

        s = self.W2.size
        self.W2 = params[idx:idx+s].reshape(self.W2.shape)
        idx += s

        s = self.b2.size
        self.b2 = params[idx:idx+s]
        idx += s

        s = self.W3.size
        self.W3 = params[idx:idx+s].reshape(self.W3.shape)
        idx += s

        s = self.b3.size
        self.b3 = params[idx:idx+s]

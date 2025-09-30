import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Activation Function Implementations ---

def get_activation(name):
    """
    Returns the activation function and its derivative based on the name.
    """
    if name == 'sigmoid':
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))
        def sigmoid_derivative(x):
            s = sigmoid(x)
            return s * (1 - s)
        return sigmoid, sigmoid_derivative

    elif name == 'tanh':
        def tanh(x):
            return np.tanh(x)
        def tanh_derivative(x):
            return 1 - np.tanh(x)**2
        return tanh, tanh_derivative

    elif name == 'relu':
        def relu(x):
            return np.maximum(0, x)
        def relu_derivative(x):
            return np.where(x > 0, 1, 0)
        return relu, relu_derivative

    elif name == 'step':
        def step(x):
            return np.where(x >= 0, 1, 0)
        def step_derivative(x): # Derivative is 0 everywhere except at 0 where it's undefined
            return np.zeros_like(x)
        return step, step_derivative
    
    raise ValueError(f"Unknown activation function: {name}")

# --- 2. Simple Neural Network Implementation ---

class NeuralNetwork:
    """
    A simple Multi-Layer Perceptron with one hidden layer.
    """
    def __init__(self, input_size, hidden_size, output_size, hidden_activation='relu'):
        # Initialize weights and biases
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        
        # Load activation function for the hidden layer
        self.hidden_activation, self.hidden_activation_derivative = get_activation(hidden_activation)
        # Output layer uses sigmoid for binary classification
        self.output_activation, _ = get_activation('sigmoid')

    def forward(self, X):
        # Forward pass: input -> hidden -> output
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.hidden_activation(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.output_activation(self.z2)
        return self.a2

    def backward(self, X, y, output, learning_rate):
        # Backpropagation
        # Calculate the error at the output layer
        error_output = y - output
        delta_output = error_output * self.output_activation(self.z2) * (1 - self.output_activation(self.z2))

        # Propagate error to the hidden layer
        error_hidden = np.dot(delta_output, self.W2.T)
        delta_hidden = error_hidden * self.hidden_activation_derivative(self.z1)

        # Update weights and biases
        self.W2 += np.dot(self.a1.T, delta_output) * learning_rate
        self.b2 += np.sum(delta_output, axis=0, keepdims=True) * learning_rate
        self.W1 += np.dot(X.T, delta_hidden) * learning_rate
        self.b1 += np.sum(delta_hidden, axis=0, keepdims=True) * learning_rate

    def train(self, X, y, epochs=10000, learning_rate=0.01):
        loss_history = []
        for epoch in range(epochs):
            output = self.forward(X)
            self.backward(X, y, output, learning_rate)
            
            # Calculate and store the loss (Mean Squared Error)
            loss = np.mean((y - output) ** 2)
            loss_history.append(loss)
        return loss_history

    def predict(self, X):
        return self.forward(X)

# --- 3. Visualization Helper Function ---

def plot_decision_boundary(model, X, y):
    """
    Plots the decision boundary for a trained model on the XOR dataset.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    plt.style.use('seaborn-v0_8-darkgrid')

    # Create a meshgrid
    x_min, x_max = X[:, 0].min() - 0.2, X[:, 0].max() + 0.2
    y_min, y_max = X[:, 1].min() - 0.2, X[:, 1].max() + 0.2
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))

    # Predict over the entire grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = (Z > 0.5).astype(int) # Apply threshold
    Z = Z.reshape(xx.shape)

    # Plot the contour and data points
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    sns.scatterplot(
        x=X[:, 0], y=X[:, 1], hue=y.flatten(), style=y.flatten(),
        s=200, ax=ax, palette={0: 'red', 1: 'blue'}, markers={0: 'X', 1: 'o'},
        edgecolor='black', linewidth=1.5
    )

    ax.set_title("Neural Network Decision Boundary for XOR", fontsize=16, fontweight='bold')
    ax.set_xlabel("Input 1")
    ax.set_ylabel("Input 2")
    ax.legend(title='Output')
    return fig
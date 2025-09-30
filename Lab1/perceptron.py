import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class Perceptron:
    """A simple Single Layer Perceptron model."""

    def __init__(self, input_size, learning_rate=0.1, epochs=100):
        # Initialize weights randomly, plus one for the bias (self.weights[0])
        self.weights = np.random.rand(input_size + 1)
        self.learning_rate = learning_rate
        self.epochs = epochs

    def activation_fn(self, x):
        """Step activation function."""
        return 1 if x >= 0 else 0

    def predict(self, inputs):
        """Predict the output for a given input."""
        # The dot product handles the inputs and weights, then add the bias
        summation = np.dot(inputs, self.weights[1:]) + self.weights[0]
        return self.activation_fn(summation)

    def train(self, training_inputs, labels):
        """Train the perceptron."""
        for _ in range(self.epochs):
            for inputs, label in zip(training_inputs, labels):
                prediction = self.predict(inputs)
                error = label - prediction
                # Update weights (self.weights[1:])
                self.weights[1:] += self.learning_rate * error * inputs
                # Update bias (self.weights[0])
                self.weights[0] += self.learning_rate * error


def plot_decision_boundary(perceptron, gate_name, training_inputs, labels):
    """
    Plots the decision boundary of a trained perceptron.
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot the data points with different styles for each class
    sns.scatterplot(
        x=training_inputs[:, 0], y=training_inputs[:, 1], hue=labels, style=labels,
        s=200, ax=ax, palette={0: 'red', 1: 'green'}, markers={0: 'X', 1: 'o'},
        edgecolor='black', linewidth=1.5,
        legend='full'
    )

    # Calculate the decision boundary line
    # w1*x1 + w2*x2 + b = 0  =>  x2 = (-w1*x1 - b) / w2
    w1, w2 = perceptron.weights[1:]
    bias = perceptron.weights[0]
    
    x_min, x_max = -0.5, 1.5
    xx = np.linspace(x_min, x_max, 100)

    # Avoid division by zero if w2 is close to zero
    if abs(w2) > 1e-5:
        yy = (-w1 * xx - bias) / w2
    else: # If w2 is zero, the line is vertical
        yy = np.linspace(-0.5, 1.5, 100)
        xx = np.full_like(yy, -bias / w1 if abs(w1) > 1e-5 else 0)

    ax.plot(xx, yy, color='blue', linestyle='--', linewidth=2, label='Decision Boundary')

    # Formatting the plot
    ax.set_title(f'Perceptron Decision Boundary for {gate_name} Gate', fontsize=16, fontweight='bold')
    ax.set_xlabel('Input 1', fontsize=12)
    ax.set_ylabel('Input 2', fontsize=12)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.grid(True, which='both', linestyle=':', linewidth=0.5)
    ax.legend()
    plt.tight_layout()

    return fig
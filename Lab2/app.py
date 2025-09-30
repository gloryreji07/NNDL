import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Import functions and classes from your neural_network.py file
from neural_network import get_activation, NeuralNetwork, plot_decision_boundary

st.set_page_config(layout="wide", page_title="Activation Function Explorer")

st.sidebar.title("🧠 Neural Network Lab 2")
st.sidebar.markdown("Explore activation functions and train a simple neural network.")

# --- App Mode Selection ---
app_mode = st.sidebar.selectbox(
    "Choose a Task",
    ["Visualize Activation Functions", "Train a Neural Network (XOR Problem)"]
)

# =====================================================================================
# --- TASK 1: VISUALIZE ACTIVATION FUNCTIONS ---
# =====================================================================================
if app_mode == "Visualize Activation Functions":
    st.title("🔬 Exploring Activation Functions")
    st.markdown("Select an activation function to see how it transforms input values and what its derivative (gradient) looks like.")
    
    act_name = st.selectbox(
        "Select Activation Function",
        ['step', 'sigmoid', 'tanh', 'relu']
    )

    activation_fn, derivative_fn = get_activation(act_name)
    x = np.linspace(-10, 10, 200)
    y = activation_fn(x)
    y_deriv = derivative_fn(x)

    # Plotting
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, y, label=f'{act_name.capitalize()} Function', color='blue', linewidth=2)
    ax.plot(x, y_deriv, label=f'{act_name.capitalize()} Derivative (Gradient)', color='orange', linestyle='--', linewidth=2)
    ax.set_title(f'{act_name.capitalize()} Activation Function & its Derivative', fontsize=16)
    ax.set_xlabel('Input Value (x)')
    ax.set_ylabel('Output Value (y)')
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    # Explanations for each function
    st.subheader("Key Properties")
    if act_name == 'sigmoid':
        st.info("**Range:** (0, 1). **Use:** Good for binary classification output layers. **Problem:** Suffers from the 'vanishing gradient' problem, where gradients become very small for large positive or negative inputs, slowing down training.")
    elif act_name == 'tanh':
        st.info("**Range:** (-1, 1). **Use:** Often preferred over sigmoid for hidden layers because it is zero-centered, which can help with training. **Problem:** Also suffers from the vanishing gradient problem, but less severely than sigmoid.")
    elif act_name == 'relu':
        st.info("**Range:** [0, ∞). **Use:** The most popular activation function for hidden layers. It's computationally efficient and avoids vanishing gradients for positive inputs. **Problem:** Can suffer from the 'dying ReLU' problem, where neurons can become inactive and stop learning if they only receive negative inputs.")
    elif act_name == 'step':
        st.info("**Range:** {0, 1}. **Use:** Historically important (the basis of the original Perceptron). **Problem:** Not used in modern networks because its derivative is zero almost everywhere, making it impossible to train with gradient-based methods like backpropagation.")

# =====================================================================================
# --- TASK 2: TRAIN A NEURAL NETWORK ---
# =====================================================================================
elif app_mode == "Train a Neural Network (XOR Problem)":
    st.title("⚙️ Training a Neural Network on the XOR Problem")
    st.markdown("The XOR problem is a classic non-linearly separable task. A single-layer perceptron cannot solve it, but a multi-layer network can. Here, we compare the performance of different activation functions in the hidden layer.")

    # --- XOR Dataset ---
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    # --- Sidebar Configuration ---
    st.sidebar.header("Network Parameters")
    hidden_activation = st.sidebar.selectbox("Hidden Layer Activation", ['relu', 'tanh', 'sigmoid'])
    learning_rate = st.sidebar.slider("Learning Rate", 0.001, 0.1, 0.05, 0.001)
    epochs = st.sidebar.slider("Training Epochs", 1000, 20000, 10000, 1000)

    # --- Training and Display ---
    if st.sidebar.button("Train Network"):
        # Create and train the model
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1, hidden_activation=hidden_activation)
        loss_history = nn.train(X, y, epochs=epochs, learning_rate=learning_rate)

        st.subheader("Training Results")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Final Predictions")
            predictions = nn.predict(X)
            results_df = pd.DataFrame({
                "Input 1": X[:, 0],
                "Input 2": X[:, 1],
                "Target": y.flatten(),
                "Prediction": predictions.flatten(),
                "Predicted Class": (predictions > 0.5).astype(int).flatten()
            })
            st.dataframe(results_df.style.format({"Prediction": "{:.4f}"}))

            st.markdown("#### Training Loss")
            st.line_chart(loss_history)

        with col2:
            st.markdown("#### Decision Boundary")
            fig = plot_decision_boundary(nn, X, y)
            st.pyplot(fig)
            plt.close(fig)

    else:
        st.info("Configure the network parameters in the sidebar and click 'Train Network' to begin.")
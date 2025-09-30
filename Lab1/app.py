import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Import the class and function from your perceptron.py file
from perceptron import Perceptron, plot_decision_boundary

st.set_page_config(layout="wide")
st.title("🧠 Single Layer Perceptron for Logic Gates")

# --- Datasets for Logic Gates ---
datasets = {
    "AND": (np.array([[0,0], [0,1], [1,0], [1,1]]), np.array([0, 0, 0, 1])),
    "OR": (np.array([[0,0], [0,1], [1,0], [1,1]]), np.array([0, 1, 1, 1])),
    "AND-NOT": (np.array([[0,0], [0,1], [1,0], [1,1]]), np.array([0, 0, 1, 0])),
    "XOR": (np.array([[0,0], [0,1], [1,0], [1,1]]), np.array([0, 1, 1, 0]))
}

# --- Sidebar for User Input ---
st.sidebar.header("Configuration")
gate_selection = st.sidebar.selectbox("Choose a Logic Gate", list(datasets.keys()))

st.sidebar.header("Test Inputs")
input1 = st.sidebar.radio("Input 1", [0, 1], horizontal=True)
input2 = st.sidebar.radio("Input 2", [0, 1], horizontal=True)

# --- Main Page Layout ---
col1, col2 = st.columns([1, 1.5]) # Create two columns

with col1:
    # --- Model Training and Information ---
    st.header(f"Training: {gate_selection} Gate")

    # Get data for the selected gate
    training_inputs, labels = datasets[gate_selection]

    # Create and train a new perceptron instance each time for fresh results
    model = Perceptron(input_size=2, epochs=500)
    model.train(training_inputs, labels)

    st.write("**Training Complete!**")
    st.write(f"**Final Weights:** `{np.round(model.weights[1:], 2)}`")
    st.write(f"**Final Bias:** `{np.round(model.weights[0], 2)}`")

    # --- Prediction Section ---
    st.header("Prediction")
    test_input = np.array([input1, input2])
    prediction = model.predict(test_input)

    st.write(f"For input `({input1}, {input2})`, the model predicts:")
    st.info(f"**Output: {prediction}**")

with col2:
    # --- Display Decision Boundary Plot ---
    st.header("Decision Boundary Visualization")
    
    # Generate the plot
    fig = plot_decision_boundary(model, gate_selection, training_inputs, labels)
    
    # Display the plot in Streamlit
    st.pyplot(fig)
    plt.close(fig) # Important to close the figure to free up memory

    if gate_selection == "XOR":
        st.warning(
            "**XOR is not Linearly Separable:** Notice how a single straight line "
            "cannot perfectly separate the green '1' outputs from the red '0' outputs. "
            "This is why the Single Layer Perceptron fails to learn the XOR gate."
        )
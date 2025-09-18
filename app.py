import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import io

# Set page configuration
st.set_page_config(page_title="Multinomial Classification Visualizer", layout="wide")

# Dataset
@st.cache_data
def load_data():
    """Load and return the hardcoded dataset"""
    data = np.array([
        [2104, 3, 1],
        [1600, 3, 0],
        [2400, 3, 1],
        [1416, 2, 0],
        [3000, 4, 2]
    ])
    X = data[:, :2]  # Features: Living Area, #Bedrooms
    y = data[:, 2]   # Target: Price Level
    return X, y

def softmax(z):
    """
    Numerically stable softmax function
    Args:
        z: logits matrix of shape (n_samples, n_classes)
    Returns:
        softmax probabilities of shape (n_samples, n_classes)
    """
    # Subtract max for numerical stability
    z_stable = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_stable)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def one_hot_encode(y, n_classes):
    """
    Convert labels to one-hot encoding
    Args:
        y: labels array of shape (n_samples,)
        n_classes: number of classes
    Returns:
        one-hot encoded array of shape (n_samples, n_classes)
    """
    n_samples = len(y)
    one_hot = np.zeros((n_samples, n_classes))
    one_hot[np.arange(n_samples), y.astype(int)] = 1
    return one_hot

def compute_cost(y_true, y_pred):
    """
    Compute cross-entropy cost
    Args:
        y_true: true labels (one-hot encoded)
        y_pred: predicted probabilities
    Returns:
        cross-entropy cost
    """
    # Add small epsilon to prevent log(0)
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def multinomial_logistic_regression(X, y, learning_rate=0.01, n_iterations=100):
    """
    Train multinomial logistic regression from scratch
    Args:
        X: feature matrix of shape (n_samples, n_features)
        y: target vector of shape (n_samples,)
        learning_rate: learning rate for gradient descent
        n_iterations: number of iterations
    Returns:
        W: weight matrix of shape (n_features + 1, n_classes)
        costs: list of costs for each iteration
    """
    n_samples, n_features = X.shape
    n_classes = len(np.unique(y))
    
    # Add bias term (intercept)
    X_with_bias = np.column_stack([np.ones(n_samples), X])
    
    # Initialize weights randomly
    W = np.random.normal(0, 0.01, (n_features + 1, n_classes))
    
    # One-hot encode labels
    y_one_hot = one_hot_encode(y, n_classes)
    
    costs = []
    
    for i in range(n_iterations):
        # Forward pass
        z = X_with_bias @ W
        y_pred = softmax(z)
        
        # Compute cost
        cost = compute_cost(y_one_hot, y_pred)
        costs.append(cost)
        
        # Backward pass (gradient computation)
        dW = (1/n_samples) * X_with_bias.T @ (y_pred - y_one_hot)
        
        # Update weights
        W -= learning_rate * dW
    
    return W, costs

def predict(X, W):
    """
    Make predictions using trained weights
    Args:
        X: feature matrix
        W: trained weights
    Returns:
        predicted class probabilities and class labels
    """
    n_samples = X.shape[0]
    X_with_bias = np.column_stack([np.ones(n_samples), X])
    z = X_with_bias @ W
    probabilities = softmax(z)
    predictions = np.argmax(probabilities, axis=1)
    return probabilities, predictions

def create_decision_boundary_plot(X, y, W, normalize=False, scaler=None):
    """
    Create decision boundary visualization
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Define colors for each class
    colors = ['red', 'blue', 'green']
    class_names = ['Low (0)', 'Medium (1)', 'High (2)']
    
    # Create a mesh for decision boundary
    if normalize and scaler is not None:
        # Use the range of normalized data
        X_normalized = scaler.transform(X)
        x_min, x_max = X_normalized[:, 0].min() - 1, X_normalized[:, 0].max() + 1
        y_min, y_max = X_normalized[:, 1].min() - 1, X_normalized[:, 1].max() + 1
        
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                            np.linspace(y_min, y_max, 100))
        
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        _, Z = predict(mesh_points, W)
        Z = Z.reshape(xx.shape)
        
        # Plot decision boundary
        ax.contourf(xx, yy, Z, alpha=0.3, colors=colors)
        
        # Plot data points
        for i in range(3):
            mask = y == i
            ax.scatter(X_normalized[mask, 0], X_normalized[mask, 1], 
                      c=colors[i], label=class_names[i], s=100, edgecolors='black')
        
        ax.set_xlabel('Living Area (Normalized)')
        ax.set_ylabel('#Bedrooms (Normalized)')
        
    else:
        # Use original scale
        x_min, x_max = X[:, 0].min() - 200, X[:, 0].max() + 200
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                            np.linspace(y_min, y_max, 100))
        
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        
        # Normalize mesh points if needed
        if normalize and scaler is not None:
            mesh_points_norm = scaler.transform(mesh_points)
            _, Z = predict(mesh_points_norm, W)
        else:
            _, Z = predict(mesh_points, W)
            
        Z = Z.reshape(xx.shape)
        
        # Plot decision boundary
        ax.contourf(xx, yy, Z, alpha=0.3, colors=colors)
        
        # Plot data points
        for i in range(3):
            mask = y == i
            ax.scatter(X[mask, 0], X[mask, 1], 
                      c=colors[i], label=class_names[i], s=100, edgecolors='black')
        
        ax.set_xlabel('Living Area (sq ft)')
        ax.set_ylabel('#Bedrooms')
    
    ax.set_title('Decision Boundary Visualization')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def create_cost_plot(costs):
    """
    Create cost function convergence plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(1, len(costs) + 1), costs, 'b-', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Cost (Cross-Entropy Loss)')
    ax.set_title('Cost Function Convergence')
    ax.grid(True, alpha=0.3)
    
    # Add some formatting
    if len(costs) > 0:
        ax.set_ylim(bottom=0)
    
    return fig

# Main Streamlit App
def main():
    st.title("🎯 Multinomial Classification Visualizer")
    st.markdown("---")
    
    # Load data
    X, y = load_data()
    
    # Sidebar controls
    st.sidebar.header("Training Parameters")
    
    learning_rate = st.sidebar.slider(
        "Learning Rate (α)", 
        min_value=0.0001, 
        max_value=1.0, 
        value=0.01, 
        step=0.0001,
        format="%.4f"
    )
    
    n_iterations = st.sidebar.slider(
        "Number of Iterations", 
        min_value=1, 
        max_value=500, 
        value=100
    )
    
    normalize_features = st.sidebar.checkbox("Normalize Features", value=True)
    
    # Display dataset info
    st.sidebar.markdown("---")
    st.sidebar.header("Dataset Information")
    st.sidebar.write("**Features:**")
    st.sidebar.write("• Living Area (sq ft)")
    st.sidebar.write("• Number of Bedrooms")
    st.sidebar.write("**Target Classes:**")
    st.sidebar.write("• Low (0) - Red")
    st.sidebar.write("• Medium (1) - Blue") 
    st.sidebar.write("• High (2) - Green")
    
    # Prepare data
    X_train = X.copy()
    scaler = None
    
    if normalize_features:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X)
    
    # Train model
    with st.spinner("Training model..."):
        W, costs = multinomial_logistic_regression(
            X_train, y, learning_rate, n_iterations
        )
    
    # Make predictions on training data
    _, predictions = predict(X_train, W)
    
    # Calculate accuracy
    accuracy = np.mean(predictions == y) * 100
    
    # Display results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Training Accuracy", f"{accuracy:.1f}%")
    
    with col2:
        st.metric("Final Cost", f"{costs[-1]:.4f}")
    
    with col3:
        st.metric("Iterations", n_iterations)
    
    st.markdown("---")
    
    # Create visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Decision Boundary")
        decision_fig = create_decision_boundary_plot(X, y, W, normalize_features, scaler)
        st.pyplot(decision_fig)
        plt.close(decision_fig)
    
    with col2:
        st.subheader("Cost Function Convergence")
        cost_fig = create_cost_plot(costs)
        st.pyplot(cost_fig)
        plt.close(cost_fig)
    
    # Display predictions
    st.markdown("---")
    st.subheader("Training Data Predictions")
    
    # Create a results dataframe
    results_data = []
    class_names = ['Low', 'Medium', 'High']
    
    for i in range(len(X)):
        results_data.append({
            'Living Area (sq ft)': int(X[i, 0]),
            'Bedrooms': int(X[i, 1]),
            'True Class': class_names[int(y[i])],
            'Predicted Class': class_names[predictions[i]],
            'Correct': '✅' if predictions[i] == y[i] else '❌'
        })
    
    st.table(results_data)
    
    # Add some explanatory text
    st.markdown("---")
    st.subheader("How it works")
    
    with st.expander("Click to learn about the implementation"):
        st.markdown("""
        **Multinomial Logistic Regression Implementation:**
        
        1. **Softmax Function**: Converts raw logits to probabilities for multiple classes
           ```
           softmax(z_i) = exp(z_i) / Σ(exp(z_j)) for all j
           ```
        
        2. **Cross-Entropy Loss**: Measures the difference between predicted and true distributions
           ```
           Cost = -Σ(y_true * log(y_pred))
           ```
        
        3. **Gradient Descent**: Updates weights to minimize the cost function
           ```
           W = W - α * ∇Cost
           ```
        
        **Features:**
        - ✅ Implemented from scratch using NumPy
        - ✅ Numerically stable softmax function
        - ✅ Interactive parameter tuning
        - ✅ Real-time decision boundary visualization
        - ✅ Cost function convergence tracking
        """)

if __name__ == "__main__":
    main()

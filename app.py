import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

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

def multinomial_logistic_regression(X, y, learning_rate=0.01, n_iterations=100, show_steps=False):
    """
    Train multinomial logistic regression from scratch with detailed step tracking
    Args:
        X: feature matrix of shape (n_samples, n_features)
        y: target vector of shape (n_samples,)
        learning_rate: learning rate for gradient descent
        n_iterations: number of iterations
        show_steps: whether to return detailed step information
    Returns:
        W: weight matrix of shape (n_features + 1, n_classes)
        costs: list of costs for each iteration
        step_data: detailed information for each step (if show_steps=True)
    """
    n_samples, n_features = X.shape
    n_classes = len(np.unique(y))
    
    # Add bias term (intercept)
    X_with_bias = np.column_stack([np.ones(n_samples), X])
    
    # Initialize weights randomly
    np.random.seed(42)  # For reproducible results
    W = np.random.normal(0, 0.01, (n_features + 1, n_classes))
    
    # One-hot encode labels
    y_one_hot = one_hot_encode(y, n_classes)
    
    costs = []
    step_data = []
    
    for i in range(n_iterations):
        # Forward pass
        z = X_with_bias @ W  # Linear combination
        y_pred = softmax(z)  # Softmax probabilities
        
        # Compute cost
        cost = compute_cost(y_one_hot, y_pred)
        costs.append(cost)
        
        # Backward pass (gradient computation)
        error = y_pred - y_one_hot  # Prediction error
        dW = (1/n_samples) * X_with_bias.T @ error  # Gradient
        
        # Store step information for visualization
        if show_steps and (i < 5 or i % max(1, n_iterations // 10) == 0 or i == n_iterations - 1):
            step_info = {
                'iteration': i + 1,
                'weights': W.copy(),
                'z_values': z.copy(),
                'probabilities': y_pred.copy(),
                'cost': cost,
                'error': error.copy(),
                'gradient': dW.copy(),
                'learning_rate': learning_rate
            }
            step_data.append(step_info)
        
        # Update weights
        W -= learning_rate * dW
    
    if show_steps:
        return W, costs, step_data
    else:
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

def display_step_by_step_calculation(step_data, X, y, normalize=False, scaler=None):
    """
    Display detailed step-by-step calculations
    """
    st.header("🔍 Step-by-Step Mathematical Process")
    
    # Add explanatory text
    st.markdown("""
    **Understanding Multinomial Logistic Regression:**
    
    This visualization shows the mathematical steps the algorithm takes to learn from data.
    Select an iteration below to see the detailed calculations for that step.
    """)
    
    # Step selector
    iteration_options = [f"Iteration {step['iteration']}" for step in step_data]
    selected_iteration = st.selectbox("Select iteration to examine:", iteration_options)
    
    # Get the selected step
    step_idx = iteration_options.index(selected_iteration)
    step = step_data[step_idx]
    
    st.markdown(f"### 📊 Detailed Analysis - {selected_iteration}")
    
    # Create tabs for different calculation steps
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1️⃣ Input Data", 
        "2️⃣ Linear Combination", 
        "3️⃣ Softmax Probabilities", 
        "4️⃣ Cost Calculation", 
        "5️⃣ Gradient & Update"
    ])
    
    with tab1:
        st.subheader("Input Data & Current Weights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Feature Matrix (X) with Bias:**")
            X_display = X.copy()
            if normalize and scaler is not None:
                X_display = scaler.transform(X_display)
            
            # Add bias column
            X_with_bias = np.column_stack([np.ones(len(X_display)), X_display])
            
            # Create a nice display without pandas
            st.write("Bias | Living Area | #Bedrooms")
            for i, row in enumerate(X_with_bias):
                st.write(f"Sample {i+1}: {row[0]:.1f} | {row[1]:.2f} | {row[2]:.2f}")
        
        with col2:
            st.write("**Current Weights (W):**")
            class_names = ['Low (0)', 'Medium (1)', 'High (2)']
            feature_names = ['Bias', 'Living Area', '#Bedrooms']
            
            st.write("Feature \\ Class | Low (0) | Medium (1) | High (2)")
            for i, feature in enumerate(feature_names):
                weights_row = step['weights'][i]
                st.write(f"{feature}: {weights_row[0]:.4f} | {weights_row[1]:.4f} | {weights_row[2]:.4f}")
        
        st.write("**True Labels (One-Hot Encoded):**")
        y_one_hot = one_hot_encode(y, 3)
        st.write("Sample | Low (0) | Medium (1) | High (2)")
        for i, row in enumerate(y_one_hot):
            st.write(f"Sample {i+1}: {row[0]:.0f} | {row[1]:.0f} | {row[2]:.0f}")
    
    with tab2:
        st.subheader("Linear Combination: Z = X @ W")
        
        st.latex(r"Z = X \cdot W + b")
        st.write("Where each element z_ij represents the linear score for sample i and class j")
        
        class_names = ['Low (0)', 'Medium (1)', 'High (2)']
        st.write("Sample | Low (0) | Medium (1) | High (2)")
        for i, row in enumerate(step['z_values']):
            st.write(f"Sample {i+1}: {row[0]:.4f} | {row[1]:.4f} | {row[2]:.4f}")
        
        st.write("**Interpretation:**")
        st.write("- Higher values indicate stronger evidence for that class")
        st.write("- These raw scores will be converted to probabilities using softmax")
    
    with tab3:
        st.subheader("Softmax Probabilities")
        
        st.latex(r"P(y=k|x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}")
        st.write("Softmax converts raw scores to probabilities that sum to 1")
        
        class_names = ['Low (0)', 'Medium (1)', 'High (2)']
        st.write("Sample | Low (0) | Medium (1) | High (2)")
        for i, row in enumerate(step['probabilities']):
            st.write(f"Sample {i+1}: {row[0]:.4f} | {row[1]:.4f} | {row[2]:.4f}")
        
        # Show probability sums
        prob_sums = step['probabilities'].sum(axis=1)
        st.write("**Verification - Probability sums (should be 1.0):**")
        for i, sum_val in enumerate(prob_sums):
            st.write(f"Sample {i+1}: {sum_val:.6f}")
        
        # Predicted classes
        predicted_classes = np.argmax(step['probabilities'], axis=1)
        class_names_short = ['Low', 'Medium', 'High']
        st.write("**Predicted Classes:**")
        for i, pred in enumerate(predicted_classes):
            prob = step['probabilities'][i][pred]
            st.write(f"Sample {i+1}: {class_names_short[pred]} ({prob:.4f})")
    
    with tab4:
        st.subheader("Cross-Entropy Cost Calculation")
        
        st.latex(r"Cost = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K} y_{ik} \log(\hat{y}_{ik})")
        
        st.write(f"**Current Cost: {step['cost']:.6f}**")
        
        # Show individual sample contributions
        y_one_hot = one_hot_encode(y, 3)
        epsilon = 1e-15
        y_pred_clipped = np.clip(step['probabilities'], epsilon, 1 - epsilon)
        individual_costs = -np.sum(y_one_hot * np.log(y_pred_clipped), axis=1)
        
        st.write("**Individual Sample Contributions to Cost:**")
        class_names_short = ['Low', 'Medium', 'High']
        for i, cost in enumerate(individual_costs):
            true_class = class_names_short[int(y[i])]
            predicted_prob = step['probabilities'][i][int(y[i])]
            st.write(f"Sample {i+1} (True: {true_class}): {cost:.6f} (Predicted prob: {predicted_prob:.4f})")
        
        st.write("**Cost Interpretation:**")
        st.write("- Lower cost = better predictions")
        st.write("- Cost approaches 0 when predicted probability for true class approaches 1")
        st.write("- Cost increases when predicted probability for true class decreases")
    
    with tab5:
        st.subheader("Gradient Calculation & Weight Update")
        
        st.latex(r"\frac{\partial Cost}{\partial W} = \frac{1}{m} X^T (\hat{y} - y)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Prediction Error (ŷ - y):**")
            class_names = ['Low (0)', 'Medium (1)', 'High (2)']
            st.write("Sample | Low (0) | Medium (1) | High (2)")
            for i, row in enumerate(step['error']):
                st.write(f"Sample {i+1}: {row[0]:.4f} | {row[1]:.4f} | {row[2]:.4f}")
        
        with col2:
            st.write("**Gradient (∂Cost/∂W):**")
            feature_names = ['Bias', 'Living Area', '#Bedrooms']
            st.write("Feature \\ Class | Low (0) | Medium (1) | High (2)")
            for i, feature in enumerate(feature_names):
                grad_row = step['gradient'][i]
                st.write(f"{feature}: {grad_row[0]:.6f} | {grad_row[1]:.6f} | {grad_row[2]:.6f}")
        
        st.write("**Weight Update Rule:**")
        st.latex(r"W_{new} = W_{old} - \alpha \cdot \frac{\partial Cost}{\partial W}")
        st.write(f"Learning Rate (α): {step['learning_rate']}")
        
        # Show weight changes
        if step_idx > 0:
            prev_weights = step_data[step_idx-1]['weights']
            weight_change = step['weights'] - prev_weights
            st.write("**Actual Weight Changes:**")
            st.write("Feature \\ Class | Low (0) | Medium (1) | High (2)")
            for i, feature in enumerate(feature_names):
                change_row = weight_change[i]
                st.write(f"{feature}: {change_row[0]:.6f} | {change_row[1]:.6f} | {change_row[2]:.6f}")
        
        st.write("**Gradient Interpretation:**")
        st.write("- Positive gradient → decrease weight (move away from positive direction)")
        st.write("- Negative gradient → increase weight (move toward positive direction)")
        st.write("- Magnitude indicates how much to change the weight")

def create_step_visualization_plots(step_data):
    """
    Create additional visualizations for the step-by-step process
    """
    st.header("📈 Step-by-Step Training Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Cost evolution plot
        fig, ax = plt.subplots(figsize=(10, 6))
        iterations = [step['iteration'] for step in step_data]
        costs = [step['cost'] for step in step_data]
        
        ax.plot(iterations, costs, 'bo-', markersize=8, linewidth=2)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Cost')
        ax.set_title('Cost Evolution (Selected Steps)')
        ax.grid(True, alpha=0.3)
        
        # Annotate points
        for i, (iter_num, cost) in enumerate(zip(iterations, costs)):
            ax.annotate(f'{cost:.4f}', 
                       (iter_num, cost), 
                       textcoords="offset points", 
                       xytext=(0,10), 
                       ha='center')
        
        st.pyplot(fig)
        plt.close(fig)
    
    with col2:
        # Weight evolution plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Track weight changes for bias term of first class
        bias_weights = [step['weights'][0, 0] for step in step_data]
        living_area_weights = [step['weights'][1, 0] for step in step_data]
        bedroom_weights = [step['weights'][2, 0] for step in step_data]
        
        ax.plot(iterations, bias_weights, 'r-o', label='Bias (Low class)', markersize=6)
        ax.plot(iterations, living_area_weights, 'g-s', label='Living Area (Low class)', markersize=6)
        ax.plot(iterations, bedroom_weights, 'b-^', label='#Bedrooms (Low class)', markersize=6)
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Weight Value')
        ax.set_title('Weight Evolution for Low Price Class')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close(fig)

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
    
    # Add step-by-step visualization option
    show_detailed_steps = st.sidebar.checkbox("Show Step-by-Step Calculations", value=False)
    
    if show_detailed_steps:
        st.sidebar.warning("⚠️ Detailed steps will slow down training for visualization purposes")
    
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
        if show_detailed_steps:
            W, costs, step_data = multinomial_logistic_regression(
                X_train, y, learning_rate, n_iterations, show_steps=True
            )
        else:
            W, costs = multinomial_logistic_regression(
                X_train, y, learning_rate, n_iterations, show_steps=False
            )
            step_data = None
    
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
    
    # Add step-by-step calculations if enabled
    if show_detailed_steps and step_data is not None:
        st.markdown("---")
        display_step_by_step_calculation(step_data, X, y, normalize_features, scaler)
        create_step_visualization_plots(step_data)
    
    # Add some explanatory text
    st.markdown("---")
    st.subheader("📚 Mathematical Foundation & Learning Resources")
    
    with st.expander("🧮 Mathematical Formulas & Implementation Details"):
        st.markdown("""
        **Multinomial Logistic Regression Step-by-Step:**
        
        **1. Linear Combination:**
        """)
        st.latex(r"z = X \cdot W + b")
        st.markdown("""
        Where:
        - X: Feature matrix (n_samples × n_features)
        - W: Weight matrix (n_features × n_classes)
        - b: Bias terms (included in W as first row)
        
        **2. Softmax Function (Numerically Stable):**
        """)
        st.latex(r"P(y=k|x) = \frac{e^{z_k - \max(z)}}{\sum_{j=1}^{K} e^{z_j - \max(z)}}")
        st.markdown("""
        - Converts raw scores to probabilities
        - Subtracting max(z) prevents numerical overflow
        - Probabilities sum to 1 across all classes
        
        **3. Cross-Entropy Loss:**
        """)
        st.latex(r"J(\theta) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K} y_{ik} \log(\hat{y}_{ik})")
        st.markdown("""
        - Measures difference between true and predicted distributions
        - Penalizes confident wrong predictions more heavily
        - Approaches 0 when predictions are perfect
        
        **4. Gradient Calculation:**
        """)
        st.latex(r"\frac{\partial J}{\partial W} = \frac{1}{m} X^T (\hat{y} - y)")
        st.markdown("""
        - Derivative of cost function with respect to weights
        - Shows direction of steepest increase in cost
        - Used to update weights in opposite direction
        
        **5. Weight Update (Gradient Descent):**
        """)
        st.latex(r"W_{new} = W_{old} - \alpha \frac{\partial J}{\partial W}")
        st.markdown("""
        - α (alpha): Learning rate controls step size
        - Iteratively moves weights toward lower cost
        - Continues until convergence or max iterations
        """)
    
    with st.expander("🔍 Understanding the Visualizations"):
        st.markdown("""
        **Decision Boundary Plot:**
        - **Scatter Points**: Your actual data samples colored by true class
        - **Background Colors**: Model's predicted class for every point in space
        - **Boundaries**: Lines where the model changes its prediction
        
        **Cost Function Plot:**
        - **Y-axis**: Cross-entropy loss (lower is better)
        - **X-axis**: Training iterations
        - **Trend**: Should generally decrease as model learns
        
        **Step-by-Step Calculations** (when enabled):
        - **Tab 1**: Input data and current weights
        - **Tab 2**: Linear combinations (z-values)
        - **Tab 3**: Softmax probabilities
        - **Tab 4**: Cost calculation breakdown
        - **Tab 5**: Gradient computation and weight updates
        """)
    
    with st.expander("⚙️ Parameter Effects & Tips"):
        st.markdown("""
        **Learning Rate (α):**
        - **Too High (>0.1)**: Model may overshoot minimum, cost might increase
        - **Too Low (<0.001)**: Very slow learning, may need many iterations
        - **Good Range**: 0.001 - 0.1 for most problems
        
        **Number of Iterations:**
        - **Too Few**: Model doesn't fully learn the pattern
        - **Too Many**: Computational waste after convergence
        - **Watch**: Cost plot to see when learning plateaus
        
        **Feature Normalization:**
        - **Recommended**: When features have very different scales
        - **Effect**: Helps gradient descent converge faster
        - **This Dataset**: Living area (1000s) vs bedrooms (single digits)
        
        **Interpreting Results:**
        - **High Accuracy**: Model learned the pattern well
        - **Low Cost**: Confident, correct predictions
        - **Decision Boundaries**: Should separate classes logically
        """)

    with st.expander("📖 Code Implementation Highlights"):
        st.markdown("""
        **Key Implementation Features:**
        
        ✅ **From Scratch**: No scikit-learn for the model itself
        ✅ **Numerically Stable**: Softmax prevents overflow
        ✅ **Vectorized**: Efficient NumPy operations
        ✅ **Interactive**: Real-time parameter tuning
        ✅ **Educational**: Step-by-step mathematical breakdown
        
        **Libraries Used:**
        - `numpy`: All mathematical computations
        - `streamlit`: Interactive web interface
        - `matplotlib`: Plotting and visualization
        - `sklearn.preprocessing.StandardScaler`: Feature normalization only
        """)

if __name__ == "__main__":
    main()

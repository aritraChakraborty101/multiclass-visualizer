# Multinomial Classification Visualizer

An interactive Streamlit web application that implements multinomial logistic regression from scratch using gradient descent to solve a classification problem.

## Features

- **From-scratch implementation**: Multinomial logistic regression implemented using only NumPy
- **Interactive training**: Control learning rate and number of iterations in real-time
- **Decision boundary visualization**: See how the model separates different classes
- **Cost function tracking**: Watch the cross-entropy loss decrease during training
- **Feature normalization**: Optional StandardScaler preprocessing

## Dataset

The application uses a hardcoded dataset with house features:
- Living Area (sq ft)
- Number of Bedrooms
- Price Level (Low=0, Medium=1, High=2)

## Installation

1. Clone or download this repository
2. Build a python virtual environment
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the Streamlit application:
```bash
streamlit run app.py
```

The application will open in your web browser at `http://localhost:8501`

## Controls

- **Learning Rate (α)**: Controls how fast the model learns (0.0001 - 1.0)
- **Number of Iterations**: How many training steps to perform (1 - 500)
- **Normalize Features**: Whether to standardize features before training

## Implementation Details

### Core Components

1. **Softmax Function**: Numerically stable implementation that converts logits to probabilities
2. **Cross-Entropy Loss**: Cost function for multiclass classification
3. **Gradient Descent**: Optimization algorithm to minimize the cost function
4. **Decision Boundary Visualization**: Shows model predictions across the feature space

### Mathematical Foundation

- **Softmax**: `softmax(z_i) = exp(z_i) / Σ(exp(z_j))`
- **Cross-Entropy**: `Cost = -Σ(y_true * log(y_pred))`
- **Gradient Update**: `W = W - α * ∇Cost`

## Requirements

- Python 3.7+
- streamlit>=1.28.0
- numpy>=1.24.0
- matplotlib>=3.7.0
- scikit-learn>=1.3.0 (only for StandardScaler)

## License

This project is open source and available under the MIT License.

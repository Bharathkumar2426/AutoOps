"""log_feature_demo.py - End-to-End Deep Learning Log Classifier Demo.

AutoOps AI – Phase 4.1: Deep Learning Fundamentals (Examples)

This practical script demonstrates:
1. Extracting normalized numerical features from 3 sample log messages.
2. Building an end-to-end Mini Neural Network (3 inputs -> 4 hidden neurons -> 3 output classes).
3. Using ReLU for hidden activation and Softmax for output class probabilities.
4. Calculating Categorical Cross-Entropy loss against true one-hot targets.
5. Training the network for 50 epochs using Backpropagation and Gradient Descent.
6. Observing loss decrease and probability convergence on real log categories (INFO, WARNING, ERROR).
"""

import numpy as np

# Set seed for reproducible training
np.random.seed(42)

CLASSES = ["INFO", "WARNING", "ERROR"]

# ---------------------------------------------------------------------------
# 1. Sample Log Data and Feature Extraction
# ---------------------------------------------------------------------------
raw_logs = [
    {"text": "HTTP GET request to /api/v2/users returned status 200 OK", "true_class": "INFO"},
    {"text": "Database connection pool nearing capacity: 18 of 20 connections in use", "true_class": "WARNING"},
    {"text": "Database connection failed: connection pool exhausted", "true_class": "ERROR"}
]

# Simple rule-based feature extractor for demonstration:
# Feature 1: Critical error keyword score (failed, exhausted, error, timeout)
# Feature 2: Warning keyword score (nearing, capacity, slow, high, warning)
# Feature 3: Informational keyword score (ok, 200, initialized, completed, success)
def extract_features(text: str) -> np.ndarray:
    t = text.lower()
    f_err = float(any(k in t for k in ["failed", "exhausted", "error", "timeout", "deadlock"]))
    f_warn = float(any(k in t for k in ["nearing", "capacity", "slow", "high", "retry"]))
    f_info = float(any(k in t for k in ["ok", "200", "initialized", "completed", "started", "sync"]))
    return np.array([f_err, f_warn, f_info])

# One-hot encoding map
one_hot_map = {
    "INFO":    np.array([1.0, 0.0, 0.0]),
    "WARNING": np.array([0.0, 1.0, 0.0]),
    "ERROR":   np.array([0.0, 0.0, 1.0])
}

X = np.array([extract_features(item["text"]) for item in raw_logs])
Y = np.array([one_hot_map[item["true_class"]] for item in raw_logs])

print("=" * 70)
print("AUTOOPS AI: PRACTICAL DEEP LEARNING LOG CLASSIFIER DEMO")
print("=" * 70)
print("\nExtracted Features from Sample Logs:")
for i, item in enumerate(raw_logs):
    print(f"  Log {i+1} [{item['true_class']:<7}]: Features [err={X[i,0]}, warn={X[i,1]}, info={X[i,2]}]")
    print(f"    Message: \"{item['text']}\"")

# ---------------------------------------------------------------------------
# 2. Neural Network Architecture Definition
# ---------------------------------------------------------------------------
# Architecture:
# Input Layer (3) -> Hidden Layer (4, ReLU) -> Output Layer (3, Softmax)
n_input = 3
n_hidden = 4
n_output = 3

# Weights initialized with He-normal scaling
W1 = np.random.randn(n_input, n_hidden) * np.sqrt(2.0 / n_input)
b1 = np.zeros((1, n_hidden))

W2 = np.random.randn(n_hidden, n_output) * np.sqrt(2.0 / n_hidden)
b2 = np.zeros((1, n_output))

learning_rate = 0.20

def relu(z):
    return np.maximum(0.0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def categorical_cross_entropy(y_true, y_pred, eps=1e-15):
    y_pred_clipped = np.clip(y_pred, eps, 1.0)
    return -np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=1))

# ---------------------------------------------------------------------------
# 3. Training Loop with Backpropagation
# ---------------------------------------------------------------------------
print(f"\n--- TRAINING NEURAL NETWORK (50 EPOCHS, LR={learning_rate}) ---")

N = X.shape[0]

for epoch in range(1, 51):
    # --- Forward Pass ---
    # Layer 1
    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)

    # Layer 2
    Z2 = np.dot(A1, W2) + b2
    Y_hat = softmax(Z2)

    # Loss
    loss = categorical_cross_entropy(Y, Y_hat)

    # --- Backpropagation ---
    # The gradient of Categorical Cross-Entropy with Softmax simplifies elegantly to:
    # dZ2 = Y_hat - Y
    dZ2 = (Y_hat - Y) / N
    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Backprop through ReLU hidden layer:
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * relu_derivative(Z1)
    dW1 = np.dot(X.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    # --- Parameter Update (Gradient Descent) ---
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if epoch in [1, 5, 10, 25, 50]:
        acc = np.mean(np.argmax(Y_hat, axis=1) == np.argmax(Y, axis=1)) * 100
        print(f"Epoch {epoch:2d}/50 | Loss: {loss:.5f} | Training Accuracy: {acc:5.1f}%")

# ---------------------------------------------------------------------------
# 4. Final Evaluation & Prediction Probabilities
# ---------------------------------------------------------------------------
# Evaluate final converged model parameters on the dataset
Z1_final = np.dot(X, W1) + b1
A1_final = relu(Z1_final)
Z2_final = np.dot(A1_final, W2) + b2
Y_hat_final = softmax(Z2_final)

print("\n--- FINAL TRAINED CLASSIFICATION PROBABILITIES ---")
for i, item in enumerate(raw_logs):
    probs = Y_hat_final[i]
    pred_class = CLASSES[np.argmax(probs)]
    conf = probs[np.argmax(probs)] * 100
    prob_str = " | ".join([f"{c}: {p*100:5.1f}%" for c, p in zip(CLASSES, probs)])
    print(f"\nLog {i+1}: \"{item['text']}\"")
    print(f"  Target: [{item['true_class']}]  ==>  Model Predicted: [{pred_class}] (Confidence: {conf:.1f}%)")
    print(f"  Class Probabilities: [{prob_str}]")

print("\n" + "=" * 70)
print("DEMO COMPLETE: Mini neural network trained from scratch successfully.")
print("=" * 70)

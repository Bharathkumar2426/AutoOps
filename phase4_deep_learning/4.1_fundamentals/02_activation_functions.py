"""02_activation_functions.py - Non-Linear Activation Functions.

AutoOps AI – Phase 4.1: Deep Learning Fundamentals

This script demonstrates:
1. Why activation functions are required (introducing non-linearity).
2. Five essential activation functions with their mathematical definitions:
   - Sigmoid
   - Tanh (Hyperbolic Tangent)
   - ReLU (Rectified Linear Unit)
   - Leaky ReLU
   - Softmax (Multi-class probability distribution)
3. Numerical calculations on sample log pre-activation values.
4. Generating and saving a high-resolution 5-panel visualization to outputs/activation_functions.png.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless backend to save plot directly to disk
import matplotlib.pyplot as plt

print("=" * 70)
print("AUTOOPS AI – PHASE 4.1: DEEP LEARNING FUNDAMENTALS")
print("MODULE 02: ACTIVATION FUNCTIONS")
print("=" * 70)

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Why Activation Functions are Essential
# ---------------------------------------------------------------------------
print("\n--- 1. THE PURPOSE OF NON-LINEARITY ---")
print("""Without an activation function, every layer is purely linear:
  Layer 1: h = W_1 · x + b_1
  Layer 2: y = W_2 · h + b_2 = W_2 · (W_1 · x + b_1) + b_2
             = (W_2 · W_1) · x + (W_2 · b_1 + b_2)
             = W_combined · x + b_combined

No matter how many layers a deep network has, without non-linear activations,
it mathematically collapses into a single linear regression model!
Activation functions enable networks to learn arbitrary complex curves,
decision boundaries, and relationships between software log features.
""")

# ---------------------------------------------------------------------------
# 2. Mathematical Implementations
# ---------------------------------------------------------------------------

def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sigmoid: σ(z) = 1 / (1 + e^(-z))
    Output range: (0, 1)
    Use case: Binary classification probability outputs (e.g. Is Outage? Yes/No).
    Limitation: Vanishing gradient problem for very large positive or negative z.
    """
    return 1.0 / (1.0 + np.exp(-z))


def tanh(z: np.ndarray) -> np.ndarray:
    """
    Hyperbolic Tangent: tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))
    Output range: (-1, 1)
    Use case: Zero-centered hidden layers (often easier optimization than sigmoid).
    Limitation: Still suffers from vanishing gradients at saturation extremes.
    """
    return np.tanh(z)


def relu(z: np.ndarray) -> np.ndarray:
    """
    Rectified Linear Unit: ReLU(z) = max(0, z)
    Output range: [0, ∞)
    Use case: Standard default for hidden layers in modern deep networks.
    Advantage: Extremely fast to compute, constant gradient 1 for z > 0 (no vanishing gradient).
    Limitation: 'Dying ReLU' problem when neuron gets stuck at z <= 0.
    """
    return np.maximum(0.0, z)


def leaky_relu(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """
    Leaky ReLU: LeakyReLU(z) = max(α * z, z)
    Output range: (-∞, ∞)
    Use case: Hidden layers when dying ReLU needs to be prevented.
    Advantage: Allows a small non-zero gradient (α) when z < 0.
    """
    return np.where(z > 0, z, alpha * z)


def softmax(z: np.ndarray) -> np.ndarray:
    """
    Softmax: Softmax(z_i) = e^(z_i) / Σ e^(z_j)
    Output range: (0, 1), with sum(Softmax(z)) == 1.0
    Use case: Output layer for multi-class classification (e.g. [INFO, WARNING, ERROR]).
    Implementation: Subtracts max(z) for numerical stability to prevent overflow.
    """
    # Numerical stability trick: subtract max(z) along the last axis
    exp_shifted = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)

# ---------------------------------------------------------------------------
# 3. Numerical Demonstration on Sample Log Pre-activations
# ---------------------------------------------------------------------------
print("--- 2. NUMERICAL EVALUATION ON LOG PRE-ACTIVATIONS ---")

# Sample pre-activation values z for a single neuron over 5 different log events
sample_z = np.array([-3.0, -1.0, 0.0, 1.5, 4.0])

print(f"Input Pre-activations (z): {sample_z}\n")
print(f"Sigmoid(z)   : {np.round(sigmoid(sample_z), 4)}")
print(f"Tanh(z)      : {np.round(tanh(sample_z), 4)}")
print(f"ReLU(z)      : {np.round(relu(sample_z), 4)}")
print(f"Leaky ReLU(z): {np.round(leaky_relu(sample_z), 4)}")

# Softmax applied to final raw layer logits for AutoOps categories:
# Classes: [INFO, WARNING, ERROR]
sample_logits = np.array([1.2, 0.5, 3.8])  # Logit values from network output layer
sample_probs = softmax(sample_logits)
classes = ["INFO", "WARNING", "ERROR"]

print("\n--- 3. SOFTMAX FOR MULTI-CLASS LOG CLASSIFICATION ---")
print(f"Raw Output Logits (z) : {sample_logits}")
print("Softmax Probabilities :")
for cls, prob in zip(classes, sample_probs):
    bar = "#" * int(prob * 30)
    print(f"  [{cls:<7}]: {prob * 100:5.2f}% | {bar}")
print(f"Sum of Probabilities  : {np.sum(sample_probs):.4f} (Must always equal 1.0)")

# ---------------------------------------------------------------------------
# 4. Matplotlib Visual Comparison Chart
# ---------------------------------------------------------------------------
print("\n--- 4. GENERATING ACTIVATION FUNCTION PLOTS ---")

z_domain = np.linspace(-6.0, 6.0, 500)

fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
fig.suptitle("AutoOps AI – Phase 4.1: Activation Function Comparison", fontsize=14, fontweight="bold")

# 1. Sigmoid
axes[0].plot(z_domain, sigmoid(z_domain), color="#1f77b4", linewidth=2.5)
axes[0].axhline(0, color="gray", linestyle="--", alpha=0.5)
axes[0].axhline(1, color="gray", linestyle="--", alpha=0.5)
axes[0].axvline(0, color="gray", linestyle="--", alpha=0.5)
axes[0].set_title("1. Sigmoid\nσ(z) = 1 / (1 + e^-z)", fontsize=11)
axes[0].set_ylim(-0.1, 1.1)
axes[0].set_xlabel("z")
axes[0].set_ylabel("σ(z)")
axes[0].grid(True, alpha=0.3)

# 2. Tanh
axes[1].plot(z_domain, tanh(z_domain), color="#ff7f0e", linewidth=2.5)
axes[1].axhline(0, color="gray", linestyle="--", alpha=0.5)
axes[1].axhline(1, color="gray", linestyle="--", alpha=0.5)
axes[1].axhline(-1, color="gray", linestyle="--", alpha=0.5)
axes[1].axvline(0, color="gray", linestyle="--", alpha=0.5)
axes[1].set_title("2. Tanh\ntanh(z) = (e^z - e^-z)/(e^z + e^-z)", fontsize=11)
axes[1].set_ylim(-1.2, 1.2)
axes[1].set_xlabel("z")
axes[1].set_ylabel("tanh(z)")
axes[1].grid(True, alpha=0.3)

# 3. ReLU
axes[2].plot(z_domain, relu(z_domain), color="#2ca02c", linewidth=2.5)
axes[2].axhline(0, color="gray", linestyle="--", alpha=0.5)
axes[2].axvline(0, color="gray", linestyle="--", alpha=0.5)
axes[2].set_title("3. ReLU\nReLU(z) = max(0, z)", fontsize=11)
axes[2].set_ylim(-1.0, 6.0)
axes[2].set_xlabel("z")
axes[2].set_ylabel("ReLU(z)")
axes[2].grid(True, alpha=0.3)

# 4. Leaky ReLU
axes[3].plot(z_domain, leaky_relu(z_domain, alpha=0.1), color="#d62728", linewidth=2.5)
axes[3].axhline(0, color="gray", linestyle="--", alpha=0.5)
axes[3].axvline(0, color="gray", linestyle="--", alpha=0.5)
axes[3].set_title("4. Leaky ReLU (α=0.1)\nmax(αz, z)", fontsize=11)
axes[3].set_ylim(-1.0, 6.0)
axes[3].set_xlabel("z")
axes[3].set_ylabel("LeakyReLU(z)")
axes[3].grid(True, alpha=0.3)

# 5. Softmax (Bar chart representation for 3 classes)
axes[4].bar(classes, sample_probs, color=["#3498db", "#f39c12", "#e74c3c"], width=0.55)
axes[4].set_title("5. Softmax Distribution\ne^(z_i) / Σ e^(z_j)", fontsize=11)
axes[4].set_ylim(0.0, 1.05)
axes[4].set_ylabel("Probability")
for idx, (cls, p) in enumerate(zip(classes, sample_probs)):
    axes[4].text(idx, p + 0.02, f"{p * 100:.1f}%", ha="center", fontweight="bold", fontsize=10)
axes[4].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plot_path = OUTPUTS_DIR / "activation_functions.png"
plt.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"Chart successfully generated and saved to: {plot_path}")
print("\n" + "=" * 70)
print("MODULE 02 COMPLETE: Activation functions and visualizations verified.")
print("=" * 70)

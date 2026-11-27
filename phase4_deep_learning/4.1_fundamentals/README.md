# AutoOps AI – Sub-Phase 4.1: Deep Learning Fundamentals

## 1. Objective

Sub-Phase 4.1 establishes the foundational mathematical and architectural building blocks of Deep Learning required for subsequent neural log processing, sequential anomaly detection, and deep software telemetry analysis in the AutoOps AI platform.

Rather than relying on black-box high-level frameworks at this initial stage, all concepts are implemented and explained from first principles using **Python** and **NumPy**, with **Matplotlib** visualizations.

---

## 2. Concepts & Mathematical Reference

### A. Artificial Neuron & Perceptron
- **Biological Analogy:** Dendrites (Inputs) $\rightarrow$ Soma (Weighted Sum & Bias) $\rightarrow$ Axon (Activation Function).
- **Linear Combination:**
  $$z = \mathbf{w}^T \mathbf{x} + b = \sum_{i=1}^n w_i x_i + b$$
- **Role of Bias ($b$):** Allows the neuron to shift the decision boundary independently of input values. Without a bias term, an artificial neuron is forced to pass through the origin ($z=0$ when $\mathbf{x}=\mathbf{0}$).

### B. Activation Functions
Activation functions introduce non-linear mapping capabilities. Without them, stacking multiple dense layers mathematically collapses into a single linear regression ($W_2(W_1 x + b_1) + b_2 = W_{comb} x + b_{comb}$).

| Function | Formula | Range | Key Properties & Use Cases |
| :--- | :--- | :--- | :--- |
| **Sigmoid** | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | $(0, 1)$ | Output layer for binary classification; prone to vanishing gradients. |
| **Tanh** | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | Zero-centered; often facilitates faster convergence in hidden layers. |
| **ReLU** | $\text{ReLU}(z) = \max(0, z)$ | $[0, \infty)$ | Standard for hidden layers; constant gradient 1 for $z > 0$; avoids vanishing gradients. |
| **Leaky ReLU** | $\text{LeakyReLU}(z) = \max(\alpha z, z)$ | $(-\infty, \infty)$ | Prevents the "dying ReLU" problem by providing a small gradient ($\alpha=0.01$). |
| **Softmax** | $\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0, 1)$ | Multi-class classification output layer; outputs sum to $1.0$ (calibrated probabilities). |

### C. Forward Propagation
Data moves forward through layers by applying linear combinations followed by non-linear activations:
$$Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$$
$$A^{[l]} = g^{[l]}(Z^{[l]})$$
where $g^{[l]}$ is the activation function of layer $l$.

### D. Loss Functions
Quantify the discrepancy between predictions ($\hat{y}$) and true labels ($y$):
1. **Mean Squared Error (MSE) — Regression:**
   $$\text{MSE} = \frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2$$
2. **Binary Cross-Entropy (BCE) — Two-Class Decisions:**
   $$\text{BCE} = -\frac{1}{N} \sum_{i=1}^N [y_i \ln(\hat{y}_i) + (1 - y_i) \ln(1 - \hat{y}_i)]$$
3. **Categorical Cross-Entropy (CCE) — Multi-Class Categorization:**
   $$\text{CCE} = -\frac{1}{N} \sum_{i=1}^N \sum_{c=1}^C y_{i,c} \ln(\hat{y}_{i,c})$$

### E. Backpropagation & Gradient Descent
Backpropagation evaluates the partial derivative of the scalar loss with respect to all network weights and biases via the **Chain Rule**:
$$\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial w}$$

Parameters are updated iteratively via **Gradient Descent**:
$$W \leftarrow W - \alpha \frac{\partial \mathcal{L}}{\partial W}$$
$$b \leftarrow b - \alpha \frac{\partial \mathcal{L}}{\partial b}$$
where $\alpha$ is the learning rate.

---

## 3. Directory Structure & Files

```text
phase4_deep_learning/4.1_fundamentals/
├── README.md                     # This comprehensive guide
├── 01_neuron_basics.py           # Biological neuron analogy, weights, bias, dot products
├── 02_activation_functions.py    # Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax & visualization
├── 03_forward_propagation.py     # Multi-layer forward pass & batch processing
├── 04_loss_functions.py          # MSE, BCE, CCE, and logarithmic error penalty
├── 05_backpropagation.py         # Analytical gradients, chain rule & parameter update
├── examples/
│   └── log_feature_demo.py       # End-to-end mini neural network trained on real log messages
└── outputs/
    └── activation_functions.png  # Generated 5-panel activation function curves
```

---

## 4. Execution Commands & Expected Outputs

Execute all scripts from the `D:\projects\AutoOps` project root using the Windows Python launcher:

### 1. Neuron Basics
```powershell
py -3.12 phase4_deep_learning/4.1_fundamentals/01_neuron_basics.py
```
**Expected Output:**
- Biological vs. artificial neuron component mapping.
- Step-by-step manual scalar calculation matching NumPy vectorized `np.dot(x, w) + b`.
- Bias threshold shift demonstration.
- Matrix forward calculation through a 4-neuron dense layer.
- Batch processing matrix $(2 \times 3) \cdot (3 \times 4) + (4,) \rightarrow (2 \times 4)$.

### 2. Activation Functions
```powershell
py -3.12 phase4_deep_learning/4.1_fundamentals/02_activation_functions.py
```
**Expected Output:**
- Explanation of why linear combinations without activation collapse into single-layer models.
- Numerical evaluations of Sigmoid, Tanh, ReLU, and Leaky ReLU on sample log pre-activations.
- Softmax probability distribution for `[INFO, WARNING, ERROR]`.
- Generation and saving of `phase4_deep_learning/4.1_fundamentals/outputs/activation_functions.png`.

### 3. Forward Propagation
```powershell
py -3.12 phase4_deep_learning/4.1_fundamentals/03_forward_propagation.py
```
**Expected Output:**
- Parameter count for a 3-layer MLP (3 inputs $\rightarrow$ 4 hidden $\rightarrow$ 4 hidden $\rightarrow$ 3 outputs).
- Single-sample layer-by-layer forward activation logs.
- Vectorized batch execution on 3 distinct log types (outage, warning, healthy heartbeat).

### 4. Loss Functions
```powershell
py -3.12 phase4_deep_learning/4.1_fundamentals/04_loss_functions.py
```
**Expected Output:**
- Numerical comparison of MSE on database latency predictions.
- BCE error comparison showing how confident incorrect predictions are penalized.
- CCE multi-class evaluation on `[INFO, WARNING, ERROR]`.
- Asymptotic penalty curve demonstrating that loss explodes toward infinity as confidence in true class drops.

### 5. Backpropagation
```powershell
py -3.12 phase4_deep_learning/4.1_fundamentals/05_backpropagation.py
```
**Expected Output:**
- Calculation of intermediate gradients ($\frac{\partial L}{\partial \hat{y}}$, $\frac{\partial \hat{y}}{\partial z}$, $\delta$, $\frac{\partial L}{\partial w}$, $\frac{\partial L}{\partial b}$).
- Execution of one gradient descent step with learning rate $\alpha = 0.5$.
- Mathematical confirmation that updated loss is strictly lower than initial loss.
- 10-epoch trajectory demonstrating monotonic convergence toward the true label.

### 6. Practical End-to-End Log Demo
```powershell
py -3.12 phase4_deep_learning/4.1_fundamentals/examples/log_feature_demo.py
```
**Expected Output:**
- Feature extraction from 3 real log strings (`HTTP 200`, `Connection pool nearing capacity`, `Connection failed`).
- 50-epoch training loop showing loss decreasing from $\approx 1.2$ down to $< 0.15$ and accuracy reaching $100\%$.
- Output probability distributions clearly assigning high confidence to each log's correct class.

---

## 5. Connection to Future AutoOps Phases

- **Phase 4.2 (Multi-Layer Perceptrons for Log Classification):** Will build upon these fundamentals to scale from manual 3-feature toy models to hundreds of dense embedding features extracted from the full `ml/log_dataset.csv`.
- **Phase 4.3 (Sequential & Recurrent Modeling):** Extends feed-forward propagation to sequential feedback loops (RNNs, LSTMs) to detect abnormal chains of log events over time.
- **Phase 4.4 (Transformers & Self-Attention):** Applies non-linear projections and cross-entropy optimization to understand contextual relationships across multi-line stack traces.

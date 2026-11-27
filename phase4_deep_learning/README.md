# AutoOps AI – Phase 4: Deep Learning

Welcome to **Phase 4: Deep Learning** of the **AutoOps AI Platform**.

In Phase 3, we implemented classical machine learning models (Multinomial Naive Bayes, Logistic Regression, and Support Vector Machines) to classify application log messages using TF-IDF features. 

While classical ML is effective for small, structured datasets, deep learning provides the architectural capability to learn hierarchical semantic features, sequential context, and complex non-linear patterns directly from raw software telemetry and unstructured text.

---

## Phase 4 Roadmap

```text
Phase 4: Deep Learning Architecture
├── 4.1 – Deep Learning Fundamentals (CURRENT)
│   ├── Biological & Artificial Neurons
│   ├── Activation Functions (Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax)
│   ├── Forward Propagation (Matrix Mathematics)
│   ├── Loss Functions (MSE, Binary Cross-Entropy, Categorical Cross-Entropy)
│   └── Backpropagation & Gradient Descent (Chain Rule)
│
├── 4.2 – Multi-Layer Perceptrons (MLP) for Log Classification (Upcoming)
│   ├── Dense Neural Network architectures
│   ├── Embeddings vs. TF-IDF
│   └── Mini-batch training and regularization (Dropout, Weight Decay)
│
├── 4.3 – Sequential Modeling for Log Streams (Upcoming)
│   ├── Recurrent Neural Networks (RNN)
│   └── Long Short-Term Memory (LSTM) for log event sequence anomaly detection
│
└── 4.4 – Transformer Foundations (Upcoming)
    ├── Self-Attention mechanisms
    └── Pretrained language models for software operations
```

---

## Module Overview: 4.1 Fundamentals

All scripts for Sub-Phase 4.1 are organized inside `4.1_fundamentals/`:

| File | Core Concept | Key Techniques / Formulas |
| :--- | :--- | :--- |
| `01_neuron_basics.py` | Artificial Neuron & Perceptron | Weighted sum ($z = \mathbf{w}^T \mathbf{x} + b$), vectorization with NumPy |
| `02_activation_functions.py` | Non-Linear Activation Functions | Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax, Matplotlib plots |
| `03_forward_propagation.py` | Forward Pass through an MLP | Layer-by-layer matrix transformation ($X \rightarrow H \rightarrow \hat{Y}$) |
| `04_loss_functions.py` | Quantifying Prediction Error | MSE (Regression), BCE (Binary), Categorical Cross-Entropy (Multi-class) |
| `05_backpropagation.py` | Gradient Descent & Learning | Chain rule, analytical gradients, parameter updates ($W \leftarrow W - \alpha \nabla_W L$) |
| `examples/log_feature_demo.py` | Practical AutoOps Application | Classifying log message feature vectors into INFO / WARNING / ERROR |

---

## Environment & Prerequisites

- **Python Runtime:** Python 3.12+
- **Installed Packages:**
  - `numpy` (Tensor mathematics and vectorized arrays)
  - `matplotlib` (Activation curve plotting)

No external heavy frameworks (like TensorFlow or PyTorch) are required for Sub-Phase 4.1; all fundamental math is implemented transparently from first principles using NumPy.

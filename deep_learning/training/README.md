# AutoOps AI – Deep Learning: Neural Network Training

## 1. Overview & Objective

This module establishes the comprehensive theory and practical implementation of **Neural Network Training** within the AutoOps AI platform.

While neural network architectures define how data flows forward, **training** determines how models learn from historical software telemetry, optimize their weights and biases, avoid memorizing noise, and achieve high generalization accuracy on unseen production logs.

---

## 2. Directory Structure

```text
deep_learning/training/
├── README.md                     # This comprehensive technical guide
├── gradient_descent.py           # Batch, Stochastic, and Mini-Batch Gradient Descent
├── optimizers.py                 # SGD, Momentum, RMSprop, and Adam benchmarks
├── learning_rate.py              # Learning rate tuning & schedulers (Step, Exp, Cosine)
├── batch_training.py             # Data shuffling, batch sizing, and step mechanics
├── overfitting_underfitting.py   # Bias-variance tradeoff and diagnostic loss curves
├── regularization.py             # L1 (Lasso), L2 (Weight Decay), Dropout, Early Stopping
├── examples/
│   └── train_log_classifier.py   # 180-sample multi-class training pipeline (Adam + Early Stopping)
└── outputs/
    ├── optimizer_comparison.png      # 2D landscape trajectory & loss convergence
    ├── learning_rate_dynamics.png    # High/low learning rate comparisons and decay curves
    ├── batch_training_comparison.png # Loss curves across batch sizes (1, 32, 300)
    ├── bias_variance_tradeoff.png    # Underfitting vs Overfitting vs Generalization curves
    ├── regularization_effects.png    # Validation loss & accuracy under L1/L2/Dropout
    └── training_history.png          # End-to-end training and validation metrics
```

---

## 3. Mathematical Foundations & Formulas

### A. Gradient Descent Variants
Parameters are updated in the direction opposite to the loss gradient $\nabla_\theta \mathcal{L}$:

$$\theta_{t+1} = \theta_t - \alpha \nabla_\theta \mathcal{L}$$

- **Batch Gradient Descent (BGD):** Evaluates $\nabla_\theta \mathcal{L}$ across all $N$ training samples. Exactly deterministic, but high memory footprint.
- **Stochastic Gradient Descent (SGD):** Evaluates $\nabla_\theta \mathcal{L}$ on 1 sample ($N=1$). Highly stochastic, escapes shallow local minima, but computationally inefficient.
- **Mini-Batch Gradient Descent (MBGD):** Evaluates $\nabla_\theta \mathcal{L}$ on mini-batches of size $B$ (typically 16, 32, 64). Optimal balance of hardware SIMD vectorization and gradient regularization.

### B. Optimizer Mathematical Formulations

| Optimizer | Update Equations | Key Characteristics |
| :--- | :--- | :--- |
| **Standard SGD** | $\theta_{t+1} = \theta_t - \alpha g_t$ | Baseline; oscillates heavily across ravines. |
| **SGD + Momentum** | $v_{t+1} = \beta v_t + (1-\beta) g_t$<br>$\theta_{t+1} = \theta_t - \alpha v_{t+1}$ | Accelerates in consistent directions; dampens oscillations. $\beta \approx 0.90$. |
| **RMSprop** | $s_{t+1} = \beta s_t + (1-\beta) g_t^2$<br>$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{s_{t+1} + \epsilon}} g_t$ | Scales step size inversely by moving root-mean-square gradient. $\beta \approx 0.90$. |
| **Adam** | $m_{t+1} = \beta_1 m_t + (1-\beta_1) g_t$<br>$v_{t+1} = \beta_2 v_t + (1-\beta_2) g_t^2$<br>$\hat{m} = \frac{m_{t+1}}{1-\beta_1^t}, \; \hat{v} = \frac{v_{t+1}}{1-\beta_2^t}$<br>$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}} + \epsilon} \hat{m}$ | **Industry standard**. Combines momentum and adaptive learning rates with bias correction. Default $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$. |

### C. Regularization Formulations
1. **L2 Regularization (Weight Decay / Ridge):**
   $$\mathcal{L}_{reg} = \mathcal{L}_{data} + \frac{\lambda}{2} \sum w_i^2 \implies W \leftarrow W(1 - \alpha \lambda) - \alpha \nabla_W \mathcal{L}_{data}$$
   Shrinks all weights smoothly toward zero, preventing individual features from dominating decisions.
2. **L1 Regularization (Lasso):**
   $$\mathcal{L}_{reg} = \mathcal{L}_{data} + \lambda \sum |w_i| \implies W \leftarrow W - \alpha \lambda \text{sign}(W) - \alpha \nabla_W \mathcal{L}_{data}$$
   Drives uninformative weights strictly to $0.0$, performing automatic feature selection.
3. **Inverted Dropout:**
   During training, each hidden neuron activation $a$ is set to $0$ with probability $p$. Remaining active neurons are scaled by $\frac{1}{1-p}$ so that expected values remain identical at inference time without test-time scaling.
4. **Early Stopping:**
   Monitors validation loss each epoch. When validation loss fails to decrease for `patience` consecutive epochs, training terminates and the best parameter checkpoint is restored.

---

## 4. Execution Commands & Expected Outputs

Execute all scripts from `D:\projects\AutoOps` using Python 3.12:

### 1. Gradient Descent Variants
```powershell
py -3.12 deep_learning/training/gradient_descent.py
```
**Expected Output:**
- Mathematical comparison of BGD (1 update/epoch), SGD ($N$ updates/epoch), and MBGD ($N/B$ updates/epoch).
- Parameter updates on a 120-sample regression dataset discovering true parameters `[bias=2.0, w1=1.5, w2=0.8]`.
- Summary table comparing update frequency, trajectory smoothness, and hardware efficiency.

### 2. Optimization Algorithms
```powershell
py -3.12 deep_learning/training/optimizers.py
```
**Expected Output:**
- Convergence benchmark of SGD, Momentum, RMSprop, and Adam on an anisotropic ravine surface.
- Iteration count required to reach loss $< 0.01$.
- Generates `deep_learning/training/outputs/optimizer_comparison.png`.

### 3. Learning Rate and Schedulers
```powershell
py -3.12 deep_learning/training/learning_rate.py
```
**Expected Output:**
- Simulation of learning rate extremes ($\alpha=0.02$ stalls, $\alpha=0.35$ optimal, $\alpha=1.05$ explodes).
- Formulations of Step Decay, Exponential Decay, and Cosine Annealing.
- Generates `deep_learning/training/outputs/learning_rate_dynamics.png`.

### 4. Batch & Mini-Batch Training
```powershell
py -3.12 deep_learning/training/batch_training.py
```
**Expected Output:**
- Demonstration of why shuffling before each epoch prevents intra-epoch oscillation bias.
- Empirical comparison of Full Batch ($B=300$), Mini-Batch ($B=32$), and Stochastic ($B=1$).
- Generates `deep_learning/training/outputs/batch_training_comparison.png`.

### 5. Overfitting & Underfitting Diagnostics
```powershell
py -3.12 deep_learning/training/overfitting_underfitting.py
```
**Expected Output:**
- Diagnostic training comparison:
  - Model 1 (Linear): Underfitting (high train loss, high val loss).
  - Model 2 (8-neuron MLP): Balanced generalization (low train loss, low val loss).
  - Model 3 (64-neuron MLP): Overfitting (train loss plummets to $\approx 0$, val loss diverges).
- Generates `deep_learning/training/outputs/bias_variance_tradeoff.png`.

### 6. Regularization Techniques
```powershell
py -3.12 deep_learning/training/regularization.py
```
**Expected Output:**
- Comparison of unregularized baseline vs. L2 ($\lambda=0.04$) vs. L1 ($\lambda=0.015$) vs. Dropout ($p=0.30$) vs. Early Stopping (patience=12).
- Verification that L1 drives non-essential weights to zero.
- Generates `deep_learning/training/outputs/regularization_effects.png`.

### 7. End-to-End Practical Log Classifier
```powershell
py -3.12 deep_learning/training/examples/train_log_classifier.py
```
**Expected Output:**
- 180-sample dataset preparation across 6 normalized telemetry metrics.
- 3-layer MLP trained using Mini-Batch Adam, L2 weight decay, Dropout, and Early Stopping.
- Output log showing loss progression and final validation accuracy exceeding $90\%$.
- Generates `deep_learning/training/outputs/training_history.png`.

---

## 5. Common Training Problems & Solutions

| Symptom | Probable Cause | Recommended Solution |
| :--- | :--- | :--- |
| **Loss explodes to `NaN` or $\infty$** | Learning rate too high; gradient explosion. | Lower $\alpha$; apply Gradient Clipping or Adam optimizer. |
| **Loss stays flat from epoch 1** | Learning rate too low; dead ReLUs. | Increase $\alpha$; initialize weights with He-normal; use Leaky ReLU. |
| **Train loss drops, Val loss rises** | Severe Overfitting. | Increase L2 penalty $\lambda$; add Dropout ($p=0.2-0.5$); enable Early Stopping. |
| **Both Train & Val loss remain high** | Underfitting. | Increase network depth/width; train for more epochs; add more informative features. |
| **Noisy, oscillating loss curves** | Batch size too small; learning rate too high. | Increase batch size (e.g. from 8 to 32); apply Learning Rate Decay. |

---

## 6. Connection to AutoOps AI

In production environments, log streams arrive at rates of thousands of events per second. The training techniques mastered in this module directly empower AutoOps AI:
1. **Mini-Batch Optimization:** Enables real-time streaming updates on incoming software telemetry batches without needing to recompute the entire multi-gigabyte log history.
2. **Regularization:** Prevents models from over-indexing on temporary transient infrastructure blips (e.g. a momentary spike in latency) so the classifier only flags true root-cause patterns.
3. **Adaptive Optimizers (Adam):** Ensure fast, reliable convergence across diverse software log domains without brittle manual hyperparameter tuning.

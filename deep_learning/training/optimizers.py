"""optimizers.py - Modern Neural Network Optimization Algorithms.

AutoOps AI – Deep Learning: Neural Network Training

This script demonstrates:
1. Working principles and mathematical formulations for 4 core optimizers:
   - Standard Stochastic Gradient Descent (SGD)
   - SGD with Momentum
   - RMSprop (Root Mean Square Propagation)
   - Adam (Adaptive Moment Estimation)
2. Benchmarking all four optimizers on an identical non-convex loss surface:
   The Beale / Ravine Surface (severe curvature differences along axes).
3. Visualizing convergence paths and loss reduction curves.
4. Saving a high-resolution comparative chart to outputs/optimizer_comparison.png.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("AUTOOPS AI – NEURAL NETWORK OPTIMIZERS BENCHMARK")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Test Loss Function: Anisotropic Elliptical Bowl / Ravine
# ---------------------------------------------------------------------------
# Simulates ill-conditioned loss landscapes common in deep neural networks
# where gradients along one axis are 20x steeper than along another:
#   L(x, y) = 0.5 * (0.1 * x^2 + 2.0 * y^2)
# Minimum is at (x*, y*) = (0, 0) with L(0, 0) = 0.
def loss_func(w):
    x, y = w[0], w[1]
    return 0.5 * (0.1 * (x ** 2) + 2.0 * (y ** 2))

def grad_func(w):
    x, y = w[0], w[1]
    return np.array([0.1 * x, 2.0 * y])

# Initial point far away on the plateau/ravine
START_POS = np.array([8.0, 3.5])
ITERATIONS = 80
LR = 0.45

# ---------------------------------------------------------------------------
# 2. Optimizer Implementations
# ---------------------------------------------------------------------------

# --- 1. Standard SGD ---
# Formula: θ_{t+1} = θ_t - α * g_t
def run_sgd(w_init, lr, steps):
    w = w_init.copy()
    history = [w.copy()]
    losses = [loss_func(w)]
    for _ in range(steps):
        g = grad_func(w)
        w -= lr * g
        history.append(w.copy())
        losses.append(loss_func(w))
    return np.array(history), np.array(losses)

# --- 2. SGD with Momentum ---
# Formula:
#   v_{t+1} = β * v_t + (1 - β) * g_t
#   θ_{t+1} = θ_t - α * v_{t+1}
def run_momentum(w_init, lr, steps, beta=0.85):
    w = w_init.copy()
    v = np.zeros_like(w)
    history = [w.copy()]
    losses = [loss_func(w)]
    for _ in range(steps):
        g = grad_func(w)
        v = beta * v + (1.0 - beta) * g
        w -= lr * v
        history.append(w.copy())
        losses.append(loss_func(w))
    return np.array(history), np.array(losses)

# --- 3. RMSprop ---
# Formula:
#   s_{t+1} = β * s_t + (1 - β) * (g_t^2)
#   θ_{t+1} = θ_t - (α / sqrt(s_{t+1} + ε)) * g_t
def run_rmsprop(w_init, lr, steps, beta=0.90, eps=1e-8):
    w = w_init.copy()
    s = np.zeros_like(w)
    history = [w.copy()]
    losses = [loss_func(w)]
    for _ in range(steps):
        g = grad_func(w)
        s = beta * s + (1.0 - beta) * (g ** 2)
        w -= (lr / (np.sqrt(s) + eps)) * g
        history.append(w.copy())
        losses.append(loss_func(w))
    return np.array(history), np.array(losses)

# --- 4. Adam (Adaptive Moment Estimation) ---
# Formula:
#   m_{t+1} = β_1 * m_t + (1 - β_1) * g_t               (1st moment: Mean)
#   v_{t+1} = β_2 * v_t + (1 - β_2) * (g_t^2)           (2nd moment: Uncentered Variance)
#   m_hat = m_{t+1} / (1 - β_1^t)                       (Bias-corrected 1st moment)
#   v_hat = v_{t+1} / (1 - β_2^t)                       (Bias-corrected 2nd moment)
#   θ_{t+1} = θ_t - (α / (sqrt(v_hat) + ε)) * m_hat
def run_adam(w_init, lr, steps, beta1=0.90, beta2=0.999, eps=1e-8):
    w = w_init.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    history = [w.copy()]
    losses = [loss_func(w)]
    for t in range(1, steps + 1):
        g = grad_func(w)
        # Update biased 1st and 2nd moment estimates
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g ** 2)
        # Compute bias-corrected estimates
        m_hat = m / (1.0 - (beta1 ** t))
        v_hat = v / (1.0 - (beta2 ** t))
        # Parameter update
        w -= (lr / (np.sqrt(v_hat) + eps)) * m_hat
        history.append(w.copy())
        losses.append(loss_func(w))
    return np.array(history), np.array(losses)

# ---------------------------------------------------------------------------
# 3. Execution and Evaluation
# ---------------------------------------------------------------------------
print("\n--- 1. RUNNING OPTIMIZATION BENCHMARK ---")
hist_sgd, loss_sgd = run_sgd(START_POS, lr=0.40, steps=ITERATIONS)
hist_mom, loss_mom = run_momentum(START_POS, lr=0.40, steps=ITERATIONS)
hist_rms, loss_rms = run_rmsprop(START_POS, lr=0.35, steps=ITERATIONS)
hist_adam, loss_adam = run_adam(START_POS, lr=0.40, steps=ITERATIONS)

print(f"Starting Position : ({START_POS[0]:.2f}, {START_POS[1]:.2f}) | Initial Loss: {loss_func(START_POS):.4f}")
print(f"Target Minimum    : (0.00, 0.00) | Minimum Loss: 0.0000\n")

print(f"{'Optimizer':<20} | {'Final Coordinates (x, y)':<25} | {'Final Loss':<12} | {'Steps to < 0.01':<15}")
print("-" * 78)

def steps_to_threshold(losses, thresh=0.01):
    for idx, l in enumerate(losses):
        if l <= thresh:
            return str(idx)
    return "Not reached"

optimizers_data = [
    ("Standard SGD", hist_sgd, loss_sgd),
    ("SGD + Momentum", hist_mom, loss_mom),
    ("RMSprop", hist_rms, loss_rms),
    ("Adam", hist_adam, loss_adam),
]

for name, hist, losses in optimizers_data:
    final_pos = hist[-1]
    final_loss = losses[-1]
    conv_step = steps_to_threshold(losses)
    print(f"{name:<20} | ({final_pos[0]:6.3f}, {final_pos[1]:6.3f}){'':<9} | {final_loss:<12.6f} | {conv_step:<15}")

# ---------------------------------------------------------------------------
# 4. Matplotlib Visual Comparison Chart
# ---------------------------------------------------------------------------
print("\n--- 2. GENERATING VISUALIZATION ---")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("AutoOps AI – Optimizer Convergence Comparison", fontsize=14, fontweight="bold")

# Left: 2D Contour Loss Landscape & Trajectories
X_grid = np.linspace(-1, 9, 200)
Y_grid = np.linspace(-4, 4, 200)
X_mesh, Y_mesh = np.meshgrid(X_grid, Y_grid)
Z_mesh = 0.5 * (0.1 * (X_mesh ** 2) + 2.0 * (Y_mesh ** 2))

ax1.contour(X_mesh, Y_mesh, Z_mesh, levels=30, cmap="viridis", alpha=0.6)
ax1.plot(hist_sgd[:, 0], hist_sgd[:, 1], "o-", label="SGD", color="#e74c3c", markersize=3, alpha=0.8)
ax1.plot(hist_mom[:, 0], hist_mom[:, 1], "s-", label="Momentum", color="#f39c12", markersize=3, alpha=0.8)
ax1.plot(hist_rms[:, 0], hist_rms[:, 1], "^-", label="RMSprop", color="#2980b9", markersize=3, alpha=0.8)
ax1.plot(hist_adam[:, 0], hist_adam[:, 1], "d-", label="Adam", color="#27ae60", markersize=3, alpha=0.9, linewidth=2)
ax1.plot(0, 0, "r*", markersize=14, label="Target Minimum")
ax1.set_title("2D Parameter Trajectories on Ravine Landscape")
ax1.set_xlabel("Parameter θ_1 (Slow gradient axis)")
ax1.set_ylabel("Parameter θ_2 (Steep gradient axis)")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.3)

# Right: Loss reduction across iterations
ax2.plot(loss_sgd, label="SGD", color="#e74c3c", linewidth=2)
ax2.plot(loss_mom, label="Momentum", color="#f39c12", linewidth=2)
ax2.plot(loss_rms, label="RMSprop", color="#2980b9", linewidth=2)
ax2.plot(loss_adam, label="Adam", color="#27ae60", linewidth=2.5)
ax2.set_yscale("log")
ax2.set_title("Loss Reduction per Iteration (Log Scale)")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Loss L(θ) [Log Scale]")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = OUTPUTS_DIR / "optimizer_comparison.png"
plt.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"Chart saved successfully to: {plot_path}")

# ---------------------------------------------------------------------------
# 5. Theoretical Summary & Comparison Table
# ---------------------------------------------------------------------------
print("\n" + "=" * 75)
print("3. THEORETICAL SUMMARY: ADVANTAGES & LIMITATIONS")
print("=" * 75)
print("""1. Standard SGD:
   - Pro: Simple, memory-efficient (stores only current weights).
   - Con: Oscillates heavily across ravines; easily stalls on flat plateaus.
2. SGD with Momentum:
   - Pro: Accumulates velocity in consistent directions, dampening lateral oscillations.
   - Con: Can overshoot narrow global minima if momentum parameter β is set too high.
3. RMSprop:
   - Pro: Solves differing parameter scales by normalizing updates by root mean square gradients.
   - Con: Requires manual learning rate tuning; can be sensitive to step size in deep architectures.
4. Adam (Industry Default):
   - Pro: Combines momentum + adaptive learning rates with bias correction for initial steps.
   - Con: Slightly higher memory consumption (stores two running moments per parameter).
""")
print("=" * 75)

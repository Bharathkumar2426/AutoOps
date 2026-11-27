"""learning_rate.py - Learning Rate Dynamics, Tuning, and Scheduling.

AutoOps AI – Deep Learning: Neural Network Training

This script demonstrates:
1. Core terminology definitions:
   - Learning Rate (α)
   - Epoch
   - Iteration / Step
   - Batch Size
2. The impact of extreme learning rate values:
   - Too low (stagnation)
   - Optimal (steady descent)
   - Too high (oscillation, instability, divergence)
3. Learning Rate Schedulers:
   - Step Decay (decay by factor γ every K epochs)
   - Exponential Decay (α_t = α_0 * e^(-λt))
   - Cosine Annealing (smooth periodic warm restarts / decay)
4. Matplotlib visual charts saved to outputs/learning_rate_dynamics.png.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("AUTOOPS AI – LEARNING RATE DYNAMICS AND SCHEDULING")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Terminology Definitions
# ---------------------------------------------------------------------------
print("\n--- 1. TRAINING HYPERPARAMETER TERMINOLOGY ---")
print("""Term            Definition                                      AutoOps Example
----            ----------                                      ---------------
Epoch           One complete forward & backward pass over the   Iterating through all 50,000 logs
                ENTIRE training dataset.                        once.
Batch Size      Number of training examples used in ONE         Processing 32 log events in a single
                forward/backward parameter update.              matrix tensor call.
Iteration/Step  A SINGLE parameter update (weights & biases).   If N=50,000 and Batch=32, there are
                                                                1,563 steps per epoch.
Learning Rate   Hyperparameter scaling the gradient step size:  α = 0.001 controls how far weights
(α)             θ_{t+1} = θ_t - α * ∇L                           move on each step.
""")

# ---------------------------------------------------------------------------
# 2. Simulation of Learning Rate Extremes
# ---------------------------------------------------------------------------
print("--- 2. EXPERIMENT: LEARNING RATE MAGNITUDES ---")

# Let's optimize a 1D quadratic function: L(w) = w^2 (Minimum is at w* = 0)
# Derivative: dL/dw = 2*w
def quadratic_loss(w):
    return w ** 2

def quadratic_grad(w):
    return 2.0 * w

START_W = 5.0
STEPS = 25

learning_rates = {
    "Too Low (α = 0.02)": 0.02,
    "Optimal (α = 0.35)": 0.35,
    "Too High / Oscillating (α = 0.95)": 0.95,
    "Exploding / Diverging (α = 1.05)": 1.05
}

lr_trajectories = {}
lr_losses = {}

for label, lr in learning_rates.items():
    w = START_W
    traj = [w]
    losses = [quadratic_loss(w)]
    
    for _ in range(STEPS):
        g = quadratic_grad(w)
        w = w - lr * g
        # Cap to prevent numerical overflow in visualization
        if abs(w) > 50.0:
            w = np.sign(w) * 50.0
        traj.append(w)
        losses.append(quadratic_loss(w))
        
    lr_trajectories[label] = np.array(traj)
    lr_losses[label] = np.array(losses)

for label in learning_rates:
    init_val = lr_trajectories[label][0]
    final_val = lr_trajectories[label][-1]
    final_l = lr_losses[label][-1]
    status = "Converged" if final_l < 0.01 else ("Stalled" if final_val > 1.0 else "DIVERGED")
    print(f"  {label:<35} -> Final w={final_val:7.4f} | Loss={final_l:8.4f} [{status}]")

# ---------------------------------------------------------------------------
# 3. Learning Rate Schedulers
# ---------------------------------------------------------------------------
print("\n--- 3. LEARNING RATE SCHEDULING ---")
print("""In practice, a fixed learning rate is sub-optimal:
- High learning rate is needed early to rapidly escape poor initial weights.
- Small learning rate is needed late to settle smoothly into the minimum without bouncing.
""")

TOTAL_EPOCHS = 100
BASE_LR = 0.10
epochs_range = np.arange(1, TOTAL_EPOCHS + 1)

# 1. Step Decay: Reduce α by factor γ every step_size epochs
def step_decay(epoch, base_lr=BASE_LR, drop=0.5, step_size=25):
    return base_lr * (drop ** np.floor(epoch / step_size))

# 2. Exponential Decay: α_t = α_0 * e^(-k * epoch)
def exp_decay(epoch, base_lr=BASE_LR, k=0.035):
    return base_lr * np.exp(-k * epoch)

# 3. Cosine Annealing: α_t = α_min + 0.5 * (α_max - α_min) * (1 + cos(π * epoch / T_max))
def cosine_annealing(epoch, base_lr=BASE_LR, min_lr=0.001, t_max=TOTAL_EPOCHS):
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + np.cos(np.pi * epoch / t_max))

lrs_step = [step_decay(e) for e in epochs_range]
lrs_exp = [exp_decay(e) for e in epochs_range]
lrs_cosine = [cosine_annealing(e) for e in epochs_range]

print(f"Initial Learning Rate : {BASE_LR}")
print(f"Final Step Decay LR   : {lrs_step[-1]:.6f}")
print(f"Final Exp Decay LR    : {lrs_exp[-1]:.6f}")
print(f"Final Cosine Decay LR : {lrs_cosine[-1]:.6f}")

# ---------------------------------------------------------------------------
# 4. Generating Visual Comparison Plot
# ---------------------------------------------------------------------------
print("\n--- 4. GENERATING VISUALIZATION ---")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
fig.suptitle("AutoOps AI – Learning Rate Dynamics and Schedulers", fontsize=14, fontweight="bold")

# Plot 1: Loss curves under different learning rates
colors = ["#3498db", "#2ecc71", "#e67e22", "#e74c3c"]
for (label, losses), col in zip(lr_losses.items(), colors):
    ax1.plot(losses[:18], label=label, color=col, linewidth=2.2, marker="o", markersize=3)
ax1.set_title("Impact of Learning Rate Magnitude on Loss", fontsize=11)
ax1.set_xlabel("Optimization Step")
ax1.set_ylabel("Loss L(w)")
ax1.set_ylim(-1, 35)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Learning Rate Schedules over Epochs
ax2.plot(epochs_range, lrs_step, label="Step Decay (Drop 50% every 25 ep)", color="#8e44ad", linewidth=2.5)
ax2.plot(epochs_range, lrs_exp, label="Exponential Decay (k=0.035)", color="#d35400", linewidth=2.5)
ax2.plot(epochs_range, lrs_cosine, label="Cosine Annealing", color="#16a085", linewidth=2.5)
ax2.set_title("Common Learning Rate Schedules", fontsize=11)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Effective Learning Rate (α)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = OUTPUTS_DIR / "learning_rate_dynamics.png"
plt.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"Chart saved successfully to: {plot_path}")
print("\n" + "=" * 75)
print("LEARNING RATE MODULE COMPLETE: Dynamics and schedules verified.")
print("=" * 75)

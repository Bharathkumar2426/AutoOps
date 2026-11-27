"""model_persistence.py - Model Serialization and Loading in PyTorch.

AutoOps AI – Deep Learning: PyTorch Fundamentals

This script demonstrates:
1. PyTorch's recommended persistence mechanism: Saving and loading state_dict.
2. Why state_dict (dictionary of learned tensor parameters) is preferred over full pickle objects.
3. Serializing model weights to disk (outputs/log_classifier_pytorch.pt).
4. Reconstructing model architecture and restoring weights via load_state_dict().
5. Setting model.eval() before inference.
6. Bitwise verification proving predictions before and after saving are 100% identical.
"""

from pathlib import Path
import torch
import torch.nn as nn

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SAVE_PATH = OUTPUTS_DIR / "log_classifier_pytorch.pt"

torch.manual_seed(42)

print("=" * 75)
print("AUTOOPS AI – PYTORCH MODEL PERSISTENCE (SAVING & LOADING)")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Model Definition
# ---------------------------------------------------------------------------
class AutoOpsLogNet(nn.Module):
    """3-layer MLP log classifier."""
    def __init__(self, input_dim=6, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(p=0.20),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_classes)
        )
    def forward(self, x):
        return self.net(x)

# Instantiate and train/simulate a model
model_original = AutoOpsLogNet(input_dim=6, num_classes=3)
model_original.eval()  # Set evaluation mode

# Sample test log tensor (2 samples x 6 features)
test_logs = torch.tensor([
    [0.05, 0.02, 0.15, 0.30, 0.0, 0.50],   # Normal log
    [4.50, 0.10, 6.20, 0.95, 4.0, 0.85]    # Fatal outage log
], dtype=torch.float32)

with torch.no_grad():
    original_logits = model_original(test_logs)
    original_probs = torch.softmax(original_logits, dim=-1)

print("\n--- 1. ORIGINAL INFERENCE (BEFORE SAVING) ---")
print("Original Raw Logits:\n", original_logits.round(decimals=4))
print("Original Probabilities:\n", original_probs.round(decimals=4))

# ---------------------------------------------------------------------------
# 2. Saving the Model state_dict
# ---------------------------------------------------------------------------
print("\n--- 2. SAVING MODEL STATE DICT TO DISK ---")
print("""Why state_dict is the PyTorch Standard:
- PyTorch state_dict is a standard Python dictionary mapping each layer to its parameter tensors.
- Serializing ONLY the state_dict (weights and biases) decouples parameters from exact file paths
  or class definitions, ensuring compatibility across code refactors and environments.
""")

# Inspect state_dict keys
print("Model state_dict keys:")
for key in model_original.state_dict().keys():
    print(f"  - {key}: shape {list(model_original.state_dict()[key].shape)}")

# Save to disk using torch.save
torch.save(model_original.state_dict(), MODEL_SAVE_PATH)
file_size_bytes = MODEL_SAVE_PATH.stat().st_size
print(f"\nModel state_dict saved successfully to: {MODEL_SAVE_PATH}")
print(f"File size on disk: {file_size_bytes} bytes")

# ---------------------------------------------------------------------------
# 3. Reconstructing Architecture and Loading Parameters
# ---------------------------------------------------------------------------
print("\n--- 3. RECONSTRUCTING MODEL AND RESTORING WEIGHTS ---")

# Step 1: Re-instantiate the architecture
reconstructed_model = AutoOpsLogNet(input_dim=6, num_classes=3)

# Step 2: Load weights from disk using torch.load
checkpoint = torch.load(MODEL_SAVE_PATH, weights_only=True)
reconstructed_model.load_state_dict(checkpoint)

# Step 3: CRITICAL - Set to evaluation mode!
reconstructed_model.eval()
print("✓ Reconstructed model instantiated and state_dict restored successfully.")

# ---------------------------------------------------------------------------
# 4. Running Inference After Loading & Bitwise Comparison
# ---------------------------------------------------------------------------
print("\n--- 4. BITWISE PREDICTION VERIFICATION ---")

with torch.no_grad():
    loaded_logits = reconstructed_model(test_logs)
    loaded_probs = torch.softmax(loaded_logits, dim=-1)

print("Loaded Raw Logits:\n", loaded_logits.round(decimals=4))
print("Loaded Probabilities:\n", loaded_probs.round(decimals=4))

# Bitwise verification
is_exact_match = torch.equal(original_logits, loaded_logits)
max_abs_diff = torch.max(torch.abs(original_logits - loaded_logits)).item()

print(f"\nExact Bitwise Output Match (torch.equal) : {is_exact_match}")
print(f"Maximum Absolute Difference             : {max_abs_diff:.10f}")

assert is_exact_match, "Predictions before and after loading must be 100% bitwise identical!"
print("✓ Mathematical Verification Confirmed: Saved model produces identical predictions.")

print("\n" + "=" * 75)
print("MODULE COMPLETE: PyTorch model persistence verified.")
print("=" * 75)

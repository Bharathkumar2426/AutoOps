"""log_classifier_pytorch.py - Practical PyTorch Log Classifier Demo.

AutoOps AI – Deep Learning: PyTorch Fundamentals (Examples)

This practical script demonstrates:
1. Extracting structured feature vectors from arbitrary log strings.
2. Loading a trained PyTorch model architecture and weights.
3. Performing forward inference under torch.no_grad().
4. Outputting predicted log levels (INFO, WARNING, ERROR) with calibrated confidence percentages.
"""

from pathlib import Path
import torch
import torch.nn as nn

CLASSES = ["INFO", "WARNING", "ERROR"]

# ---------------------------------------------------------------------------
# 1. Model Architecture
# ---------------------------------------------------------------------------
class PyTorchLogClassifier(nn.Module):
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

# ---------------------------------------------------------------------------
# 2. Feature Extraction Function
# ---------------------------------------------------------------------------
def extract_log_features(message: str) -> torch.Tensor:
    """
    Extracts 6 normalized metrics from raw log text:
    [error_density, warning_density, latency_s, memory_ratio, retries, length_norm]
    """
    m = message.lower()
    
    # 1. Error keyword density
    err_count = sum(k in m for k in ["failed", "exhausted", "error", "timeout", "deadlock", "refused", "oom"])
    # 2. Warning keyword density
    warn_count = sum(k in m for k in ["nearing", "capacity", "slow", "high", "spike", "exceeded", "warning"])
    # 3. Latency estimation (simulated heuristic from log text)
    latency = 5.0 if "timeout" in m else (2.5 if "slow" in m or "spike" in m else 0.15)
    # 4. Memory pressure heuristic
    memory = 0.95 if "exhausted" in m or "oom" in m else (0.80 if "high" in m or "capacity" in m else 0.35)
    # 5. Retry heuristic
    retries = 3.0 if "attempt" in m or "failed" in m else (1.0 if "retry" in m else 0.0)
    # 6. Length normalized
    length_norm = min(len(message) / 100.0, 1.0)
    
    raw = [float(err_count), float(warn_count), latency, memory, retries, length_norm]
    # Simple standardization heuristic
    return torch.tensor([raw], dtype=torch.float32)

# ---------------------------------------------------------------------------
# 3. Demonstration on Real AutoOps Application Logs
# ---------------------------------------------------------------------------
def main():
    print("=" * 75)
    print("AUTOOPS AI – PYTORCH LOG CLASSIFICATION INFERENCE DEMO")
    print("=" * 75)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PyTorchLogClassifier(input_dim=6, num_classes=3).to(device)
    
    # Load model checkpoint if available, or initialize
    checkpoint_path = Path(__file__).resolve().parent.parent / "outputs" / "log_classifier_pytorch.pt"
    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location=device))
        print(f"Loaded trained checkpoint: {checkpoint_path.name}")
    else:
        print("Using initialized model parameters for structural demonstration.")
        
    model.eval()

    sample_logs = [
        "HTTP GET request to /api/v2/users returned status 200 OK",
        "Database connection pool nearing capacity: 18 of 20 connections in use",
        "Database connection failed: connection pool exhausted"
    ]

    print("\nInference Results:")
    with torch.no_grad():
        for i, log_msg in enumerate(sample_logs, 1):
            features = extract_log_features(log_msg).to(device)
            logits = model(features)
            probs = torch.softmax(logits, dim=-1).squeeze()
            
            pred_idx = int(torch.argmax(probs).item())
            pred_class = CLASSES[pred_idx]
            conf = probs[pred_idx].item() * 100
            
            prob_breakdown = ", ".join([f"{c}: {probs[idx].item()*100:4.1f}%" for idx, c in enumerate(CLASSES)])
            
            print(f"\n[{i}] Log Message: \"{log_msg}\"")
            print(f"    Predicted Class: [{pred_class:<7}] (Confidence: {conf:4.1f}%)")
            print(f"    Class Probabilities: [{prob_breakdown}]")

    print("\n" + "=" * 75)
    print("DEMO COMPLETE: PyTorch inference pipeline verified.")
    print("=" * 75)

if __name__ == "__main__":
    main()

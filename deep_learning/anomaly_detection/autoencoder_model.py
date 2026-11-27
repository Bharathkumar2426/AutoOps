"""autoencoder_model.py - Dense Sequence Autoencoder for Log Anomaly Detection.

AutoOps AI – Phase 4.6: Anomaly Detection Using Autoencoders

This module defines LogAutoencoder:
1. Encoder: Compresses continuous log representations (dim D=32) down to latent bottleneck (z=8).
   - Linear(32, 20) -> Tanh -> Dropout(0.10)
   - Linear(20, 8) -> Tanh
2. Bottleneck:
   - Constrained bottleneck z in [-1, +1] forces the network to learn only the continuous manifold
     of normal operational telemetry.
3. Decoder:
   - Linear(8, 20) -> Tanh -> Dropout(0.10)
   - Linear(20, 32)
4. Why BatchNorm is NOT used:
   - In small-batch / small-dataset regimes (e.g. 9 training samples with batch size 4 resulting in a final batch of size 1),
     nn.BatchNorm1d crashes with a division-by-zero error on single-sample batches.
   - Clean linear projections with Tanh activations eliminate this failure mode and provide stable gradient propagation.
5. Dual Anomaly Scoring:
   - Reconstruction MSE: Mean Squared Error between input x and reconstruction x_hat.
   - Combined Score: Reconstruction MSE + alpha * Latent Centroid Deviation ||z - mu_z||^2.
"""

from pathlib import Path
from typing import Dict, Tuple, Any, Optional
import torch
import torch.nn as nn


class LogAutoencoder(nn.Module):
    """
    Symmetric Feedforward Autoencoder operating on dense continuous log representations.
    Clean linear projections with Tanh activations (no BatchNorm) prevent single-sample batch crashes.
    """
    def __init__(
        self,
        input_dim: int = 32,
        hidden_dim: int = 20,
        latent_dim: int = 8,
        dropout_p: float = 0.10
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.dropout_p = dropout_p
        self.normal_latent_centroid: Optional[torch.Tensor] = None

        # 1. Encoder network
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh()
        )

        # 2. Decoder network
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Projects input into the compressed latent space z."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstructs the continuous input from the latent space z."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Complete autoencoder forward pass: x -> z -> x_hat."""
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat

    def compute_reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes Mean Squared Error (MSE) reconstruction loss per sample:
          MSE = mean((x - x_hat)^2, dim=1)
        
        Args:
            x: Input tensor of shape (batch_size, input_dim).
            
        Returns:
            1D tensor of shape (batch_size,) containing reconstruction MSE.
        """
        with torch.no_grad():
            x_hat = self.forward(x)
            mse = torch.mean((x - x_hat) ** 2, dim=1)
        return mse

    def compute_latent_deviation(
        self,
        x: torch.Tensor,
        normal_latent_centroid: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Computes mean squared deviation in latent bottleneck space from normal training centroid:
          deviation = mean((z - mu_z)^2, dim=1)
        """
        with torch.no_grad():
            z = self.encode(x)
            centroid = normal_latent_centroid
            if centroid is None:
                centroid = self.normal_latent_centroid
            if centroid is None:
                # If no centroid registered, default to origin 0
                centroid = torch.zeros((1, self.latent_dim), device=x.device, dtype=x.dtype)
            else:
                centroid = centroid.to(device=x.device, dtype=x.dtype)
                if centroid.dim() == 1:
                    centroid = centroid.unsqueeze(0)

            dev = torch.mean((z - centroid) ** 2, dim=1)
        return dev

    def compute_combined_score(
        self,
        x: torch.Tensor,
        normal_latent_centroid: Optional[torch.Tensor] = None,
        alpha: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes both pure reconstruction MSE and experimental combined score:
          Combined = MSE(x, x_hat) + alpha * Deviation(z, mu_z)

        Returns:
            (combined_score, recon_mse, latent_dev)
        """
        with torch.no_grad():
            recon_mse = self.compute_reconstruction_error(x)
            latent_dev = self.compute_latent_deviation(x, normal_latent_centroid=normal_latent_centroid)
            combined_score = recon_mse + alpha * latent_dev
        return combined_score, recon_mse, latent_dev

    def count_parameters(self) -> Dict[str, int]:
        """Returns total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def load_compatible_checkpoint(self, checkpoint_path: Path, device: torch.device):
        """
        Safely loads a model checkpoint, strictly validating architecture dimensions
        to prevent runtime crashes caused by stale or incompatible weights.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at: {checkpoint_path}\n"
                "Please run 'py -3.12 deep_learning/anomaly_detection/train_autoencoder.py' first."
            )

        payload = torch.load(checkpoint_path, weights_only=True, map_location=device)
        
        # Check if saved payload contains metadata wrapper
        if isinstance(payload, dict) and "state_dict" in payload:
            state_dict = payload["state_dict"]
            ckpt_dim = payload.get("input_dim")
            if ckpt_dim is not None and ckpt_dim != self.input_dim:
                raise RuntimeError(
                    f"Stale checkpoint detected! Model expected input_dim={self.input_dim}, "
                    f"but checkpoint has input_dim={ckpt_dim}.\n"
                    "Please retrain with: py -3.12 deep_learning/anomaly_detection/train_autoencoder.py"
                )
            if "normal_latent_centroid" in payload and payload["normal_latent_centroid"] is not None:
                centroid_list = payload["normal_latent_centroid"]
                self.normal_latent_centroid = torch.tensor(centroid_list, dtype=torch.float32, device=device)
        else:
            state_dict = payload

        # Validate tensor shapes against current model
        for param_name, tensor in state_dict.items():
            if param_name in self.state_dict():
                expected_shape = self.state_dict()[param_name].shape
                if tensor.shape != expected_shape:
                    raise RuntimeError(
                        f"Architecture mismatch for '{param_name}': checkpoint shape is {tensor.shape}, "
                        f"but model requires {expected_shape}.\n"
                        "Please retrain with: py -3.12 deep_learning/anomaly_detection/train_autoencoder.py"
                    )

        self.load_state_dict(state_dict, strict=True)
        self.eval()


if __name__ == "__main__":
    print("=" * 75)
    print("AUTOOPS AI – DENSE AUTOENCODER ARCHITECTURE VERIFICATION")
    print("=" * 75)

    input_dim = 32
    model = LogAutoencoder(input_dim=input_dim, hidden_dim=20, latent_dim=8)
    params = model.count_parameters()

    print(f"Input Feature Dimension  : {input_dim}")
    print(f"Hidden Layer Dimension   : {model.hidden_dim}")
    print(f"Bottleneck Latent Space  : {model.latent_dim} (Compression: {input_dim / model.latent_dim:.1f}x)")
    print(f"Total Parameters         : {params['total']:,}")

    # Single-sample batch test to verify no BatchNorm crashes occur
    model.eval()
    single_x = torch.randn((1, input_dim), dtype=torch.float32)
    single_x = single_x / torch.norm(single_x, dim=1, keepdim=True)
    single_out = model(single_x)
    single_score = model.compute_reconstruction_error(single_x)
    comb_score, _, lat_score = model.compute_combined_score(single_x)

    print(f"\nSingle-Sample Batch Test (N=1) : Shape {single_out.shape} -> Verified OK!")
    print(f"Reconstruction MSE Score      : {single_score.item():.5f}")
    print(f"Combined Anomaly Score        : {comb_score.item():.5f}")

    print("\n" + "=" * 75)
    print("AUTOENCODER ARCHITECTURE VERIFIED.")
    print("=" * 75)

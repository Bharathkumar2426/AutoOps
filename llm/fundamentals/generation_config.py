"""generation_config.py - Validated Generation Parameters for LLMs.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides a validated configuration dataclass for LLM inference parameters:
1. Temperature: Controls sampling entropy (0.0 = greedy deterministic, 2.0 = highly exploratory).
2. Top-k: Limits candidate token pool to k highest probabilities.
3. Top-p (Nucleus): Dynamic cumulative probability threshold.
4. Max Output Tokens: Caps completion length.
5. Stop Sequences: Early-stopping token delimiters.
6. AutoOps Task Presets:
   - deterministic() -> T=0.0 (triage, log diagnosis, code analysis).
   - balanced()      -> T=0.3 (general engineering explanations).
   - creative()      -> T=0.7 (test case brainstorming, synthetic data).
"""

from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field, asdict


@dataclass
class GenerationConfig:
    """
    Validated configuration governing LLM text generation.
    """
    temperature: float = 0.7
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = None
    max_output_tokens: int = 1024
    stop_sequences: List[str] = field(default_factory=list)
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    response_mime_type: Optional[str] = None
    response_schema: Optional[Any] = None

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Validates all parameter ranges and types."""
        # Temperature validation
        if not isinstance(self.temperature, (int, float)):
            raise TypeError(f"temperature must be a float, got {type(self.temperature).__name__}")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {self.temperature}")

        # Top-p validation
        if self.top_p is not None:
            if not isinstance(self.top_p, (int, float)):
                raise TypeError(f"top_p must be a float or None, got {type(self.top_p).__name__}")
            if not (0.0 < self.top_p <= 1.0):
                raise ValueError(f"top_p must be in range (0.0, 1.0], got {self.top_p}")

        # Top-k validation
        if self.top_k is not None:
            if not isinstance(self.top_k, int) or isinstance(self.top_k, bool):
                raise TypeError(f"top_k must be an integer or None, got {type(self.top_k).__name__}")
            if self.top_k < 1:
                raise ValueError(f"top_k must be >= 1, got {self.top_k}")

        # Max output tokens validation
        if not isinstance(self.max_output_tokens, int) or isinstance(self.max_output_tokens, bool):
            raise TypeError(f"max_output_tokens must be an integer, got {type(self.max_output_tokens).__name__}")
        if self.max_output_tokens <= 0:
            raise ValueError(f"max_output_tokens must be a positive integer, got {self.max_output_tokens}")

        # Stop sequences validation
        if not isinstance(self.stop_sequences, list):
            raise TypeError(f"stop_sequences must be a list of strings, got {type(self.stop_sequences).__name__}")
        for seq in self.stop_sequences:
            if not isinstance(seq, str) or not seq:
                raise ValueError("Each stop sequence must be a non-empty string.")

        # Penalties validation
        if not isinstance(self.presence_penalty, (int, float)) or not (-2.0 <= self.presence_penalty <= 2.0):
            raise ValueError(f"presence_penalty must be in [-2.0, 2.0], got {self.presence_penalty}")
        if not isinstance(self.frequency_penalty, (int, float)) or not (-2.0 <= self.frequency_penalty <= 2.0):
            raise ValueError(f"frequency_penalty must be in [-2.0, 2.0], got {self.frequency_penalty}")

    @classmethod
    def deterministic(cls, max_output_tokens: int = 1024, stop_sequences: Optional[List[str]] = None) -> "GenerationConfig":
        """Greedy deterministic preset (T=0.0) ideal for root-cause triage, syntax checks, and test audits."""
        return cls(
            temperature=0.0,
            top_p=1.0,
            top_k=None,
            max_output_tokens=max_output_tokens,
            stop_sequences=stop_sequences or []
        )

    @classmethod
    def balanced(cls, max_output_tokens: int = 1024, stop_sequences: Optional[List[str]] = None) -> "GenerationConfig":
        """Balanced preset (T=0.3) providing slight fluency variation while remaining fact-bound."""
        return cls(
            temperature=0.3,
            top_p=0.95,
            top_k=40,
            max_output_tokens=max_output_tokens,
            stop_sequences=stop_sequences or []
        )

    @classmethod
    def creative(cls, max_output_tokens: int = 2048, stop_sequences: Optional[List[str]] = None) -> "GenerationConfig":
        """Creative preset (T=0.7) for architectural brainstorming and synthetic test scenario generation."""
        return cls(
            temperature=0.7,
            top_p=0.90,
            top_k=50,
            max_output_tokens=max_output_tokens,
            stop_sequences=stop_sequences or []
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializes configuration to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerationConfig":
        """Instantiates and validates a GenerationConfig from a dictionary."""
        return cls(
            temperature=float(data.get("temperature", 0.7)),
            top_p=float(data["top_p"]) if data.get("top_p") is not None else None,
            top_k=int(data["top_k"]) if data.get("top_k") is not None else None,
            max_output_tokens=int(data.get("max_output_tokens", 1024)),
            stop_sequences=list(data.get("stop_sequences", [])),
            presence_penalty=float(data.get("presence_penalty", 0.0)),
            frequency_penalty=float(data.get("frequency_penalty", 0.0))
        )

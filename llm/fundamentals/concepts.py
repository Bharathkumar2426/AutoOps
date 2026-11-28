"""concepts.py - Foundational Concepts of Large Language Models (LLMs).

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides beginner-friendly, technically precise educational explanations, definitions,
and architectural foundations of Large Language Models:
1. Transformer Architecture & Autoregressive Next-Token Prediction.
2. Pretraining, Fine-Tuning (SFT, RLHF, DPO), and Inference.
3. Tokens, Subword Tokenization, and Context Windows.
4. Input Tokens vs. Output Tokens.
5. Model Parameters and VRAM Footprints.
6. Sampling Dynamics: Temperature, Top-k, Top-p (Nucleus Sampling).
7. Deterministic vs. Probabilistic Generation.
8. Hallucinations and Inherent Model Limitations.
9. Hosted vs. Open-Weight Models.
10. Quantization and Model Compression.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class LLMConcept:
    """Represents an educational LLM concept with explanation and operational relevance."""
    concept_id: str
    title: str
    short_summary: str
    technical_details: str
    operational_relevance_for_autoops: str
    mathematical_or_algorithmic_basis: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


CONCEPTS_REGISTRY: Dict[str, LLMConcept] = {
    "autoregressive_transformer": LLMConcept(
        concept_id="autoregressive_transformer",
        title="Autoregressive Decoder-Only Transformer",
        short_summary="Modern LLMs are causal decoder-only transformers that generate text token-by-token.",
        technical_details=(
            "Modern generative LLMs (GPT-4, Claude, Gemini, Llama, Qwen) use decoder-only architectures "
            "with causal self-attention masking. Each position can only attend to preceding tokens, "
            "formulating text generation as sequential conditional probability modeling."
        ),
        operational_relevance_for_autoops=(
            "When AutoOps asks an LLM to analyze a log, the model generates the diagnostic explanation "
            "sequentially based on the probability distribution conditioned on the prompt and preceding generated words."
        ),
        mathematical_or_algorithmic_basis=(
            "P(w_1, w_2, ..., w_T) = \\prod_{t=1}^{T} P(w_t \\mid w_1, ..., w_{t-1})"
        )
    ),
    "lifecycle_pretraining_finetuning": LLMConcept(
        concept_id="lifecycle_pretraining_finetuning",
        title="Pretraining vs. Supervised Fine-Tuning (SFT) vs. Alignment",
        short_summary="Pretraining learns broad world representation; fine-tuning aligns the model to follow instructions.",
        technical_details=(
            "1. Pretraining: Self-supervised next-token prediction across trillions of tokens. "
            "2. SFT (Instruction Tuning): Training on curated prompt-response pairs so the model acts as an assistant. "
            "3. Alignment (RLHF / DPO): Reinforcement learning from human feedback or direct preference optimization "
            "to ensure safety, helpfulness, and honesty."
        ),
        operational_relevance_for_autoops=(
            "Pretrained base models generate raw continuations; instruction-tuned models follow structured prompts "
            "to extract root causes and triage instructions without drifting into irrelevant prose."
        ),
        mathematical_or_algorithmic_basis=(
            "Loss = - \\sum_{t} \\log P_\\theta(w_t \\mid w_{<t})"
        )
    ),
    "tokens_and_tokenization": LLMConcept(
        concept_id="tokens_and_tokenization",
        title="Tokens and Tokenization",
        short_summary="LLMs process tokens (chunks of characters), not whole words or raw letters.",
        technical_details=(
            "Tokenizers (such as BPE, WordPiece, and SentencePiece) segment text into subwords. "
            "In English prose, 1 token is approximately 4 characters or ~0.75 words. "
            "In code, stack traces, and system logs, punctuation, hex addresses, and camelCase terms "
            "often segment into multiple small tokens, increasing token density."
        ),
        operational_relevance_for_autoops=(
            "Stack traces, regex strings, and memory dumps consume more tokens per character than natural language. "
            "Accurate token estimation prevents exceeding model context limits."
        ),
        mathematical_or_algorithmic_basis=(
            "Token Count \\approx Character Count / 4.0 (Prose) or Character Count / 3.0 (Code/Logs)"
        )
    ),
    "context_window": LLMConcept(
        concept_id="context_window",
        title="Context Window and Capacity",
        short_summary="The fixed maximum number of combined input and output tokens a model can process in one pass.",
        technical_details=(
            "The context window is determined by positional embeddings or rotary position embeddings (RoPE). "
            "It holds the system instructions, conversation history, retrieved documents, user prompt, "
            "and space reserved for the generated response."
        ),
        operational_relevance_for_autoops=(
            "When analyzing massive log dumps or full source files, AutoOps must truncate or summarize inputs "
            "to guarantee that the prompt plus requested completion fits within the model's context capacity."
        ),
        mathematical_or_algorithmic_basis=(
            "Total Tokens = Prompt Tokens + Max Output Tokens \\le Context Window"
        )
    ),
    "sampling_temperature_topk_topp": LLMConcept(
        concept_id="sampling_temperature_topk_topp",
        title="Sampling Strategies: Temperature, Top-k, and Top-p",
        short_summary="Parameters that control the randomness and diversity of token generation.",
        technical_details=(
            "1. Temperature (T): Divides raw model logits z_i by T before softmax. T=0 yields greedy deterministic "
            "argmax generation. Low T (0.1-0.3) produces focused, predictable output; higher T (0.7-1.0) increases diversity.\n"
            "2. Top-k: Restricts candidates to the top k highest probability tokens.\n"
            "3. Top-p (Nucleus Sampling): Restricts candidates to the smallest set of tokens whose cumulative probability >= p."
        ),
        operational_relevance_for_autoops=(
            "For structured root-cause extraction, test failure triage, and syntax-critical code review, "
            "AutoOps uses low temperature (0.0 to 0.2) to minimize speculative variation."
        ),
        mathematical_or_algorithmic_basis=(
            "P(w_i) = \\frac{\\exp(z_i / T)}{\\sum_j \\exp(z_j / T)}"
        )
    ),
    "hallucinations_and_limitations": LLMConcept(
        concept_id="hallucinations_and_limitations",
        title="Hallucinations and Intrinsic Limitations",
        short_summary="LLMs generate plausible text based on statistical likelihood, not verified factual grounding.",
        technical_details=(
            "Hallucinations occur when an LLM produces outputs that sound authoritative but are factually false, "
            "unsupported by the provided context, or mathematically erroneous. Inherent limitations include "
            "knowledge cutoffs, inability to execute code directly without tools, and lack of real-time environment access."
        ),
        operational_relevance_for_autoops=(
            "AutoOps prompts strictly enforce the separation of observed log facts from speculative interpretations. "
            "The system never assumes an LLM-suggested root cause is correct without verification against runtime telemetry."
        ),
        mathematical_or_algorithmic_basis=None
    ),
    "hosted_vs_open_weights": LLMConcept(
        concept_id="hosted_vs_open_weights",
        title="Hosted Proprietary APIs vs. Open-Weight Models",
        short_summary="Hosted APIs provide managed cloud inference; open-weight models enable on-premise execution.",
        technical_details=(
            "Hosted models (e.g. GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Pro) are accessed via authenticated REST APIs. "
            "Open-weight models (e.g. Llama 3.1, Qwen 2.5) release weights that organizations can run locally or in private VPCs, "
            "providing complete data privacy, offline execution, and fine-tuning control."
        ),
        operational_relevance_for_autoops=(
            "Enterprises handling sensitive proprietary source code or confidential security logs often require "
            "open-weight models hosted on internal clusters rather than transmitting logs to third-party APIs."
        ),
        mathematical_or_algorithmic_basis=None
    ),
    "quantization": LLMConcept(
        concept_id="quantization",
        title="Quantization and Model Compression",
        short_summary="Reducing numerical precision from 16-bit to 8-bit or 4-bit to shrink memory footprint.",
        technical_details=(
            "Quantization maps high-precision floating point weights (FP32 or FP16) to lower-bit representations (INT8 or INT4). "
            "Formats such as GGUF, AWQ, and GPTQ allow 7B-70B models to fit in consumer GPUs or system RAM with negligible accuracy loss."
        ),
        operational_relevance_for_autoops=(
            "Enables engineering workstations to run local debugging assistants without dedicated enterprise GPU clusters."
        ),
        mathematical_or_algorithmic_basis=(
            "Memory (Bytes) \\approx Parameters \\times (Bits / 8)"
        )
    )
}


def get_concept(concept_id: str) -> Optional[LLMConcept]:
    """Retrieves an educational concept by its unique identifier."""
    return CONCEPTS_REGISTRY.get(concept_id.lower().strip())


def list_concepts() -> List[Dict[str, Any]]:
    """Returns all registered LLM concepts as serializable dictionaries."""
    return [c.to_dict() for c in CONCEPTS_REGISTRY.values()]

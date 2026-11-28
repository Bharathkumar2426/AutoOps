"""tokenizer.py - Pretrained & Offline BERT Tokenizer Management.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.7)

Provides:
1. Environment detection: is_transformers_available().
2. Exceptions for optional dependency and missing local weights:
   - TransformersNotAvailableError
   - PretrainedModelNotFoundError
3. Pure-Python OfflineBERTTokenizer implementing BERT tokenization contracts:
   - Special tokens: [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4
   - Subword splitting with '##' prefix
   - Generation of input_ids, attention_mask, token_type_ids
   - Padding, truncation, and batch preparation
4. PretrainedTokenizerWrapper delegating to Hugging Face AutoTokenizer when installed
   and configured with local_files_only=True, or defaulting safely to OfflineBERTTokenizer.
"""

from typing import List, Dict, Tuple, Optional, Union, Any
from pathlib import Path
import re
import torch

from nlp.tokenization.tokenizers import WordTokenizer


def is_transformers_available() -> bool:
    """Returns True if the 'transformers' library is installed, False otherwise."""
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


class TransformersNotAvailableError(ImportError):
    """Raised when Hugging Face Transformers is required but not installed."""
    def __init__(self, message: Optional[str] = None):
        super().__init__(
            message or (
                "The 'transformers' package is not installed in this environment. "
                "To enable Hugging Face pretrained models, install it via: pip install transformers. "
                "AutoOps AI provides offline educational fallbacks for offline testing and learning."
            )
        )


class PretrainedModelNotFoundError(FileNotFoundError):
    """Raised when a requested pretrained model is not available in the local cache or filesystem."""
    def __init__(self, model_identifier: str, search_path: Optional[str] = None):
        msg = (
            f"Pretrained model '{model_identifier}' was not found in the local filesystem or cache. "
            "In adherence to AutoOps AI safety policies, external weights are NEVER downloaded "
            "automatically during execution. Please point to a locally cached model directory, "
            "or use the OfflineBERTTokenizer and educational classifier."
        )
        if search_path:
            msg += f" (Checked path: {search_path})"
        super().__init__(msg)


class OfflineBERTTokenizer:
    """
    Pure-Python, deterministic WordPiece-style tokenizer and batch encoder.
    Operates 100% offline with zero external network or package dependencies.
    """

    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    CLS_TOKEN = "[CLS]"
    SEP_TOKEN = "[SEP]"
    MASK_TOKEN = "[MASK]"

    PAD_IDX = 0
    UNK_IDX = 1
    CLS_IDX = 2
    SEP_IDX = 3
    MASK_IDX = 4

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        max_len: int = 128,
        lowercase: bool = True
    ):
        self.lowercase = lowercase
        self.max_len = max_len
        self.word_tokenizer = WordTokenizer(lowercase=lowercase)

        if vocab is not None:
            self.vocab = dict(vocab)
        else:
            # Default core operational vocabulary
            self.vocab: Dict[str, int] = {
                self.PAD_TOKEN: self.PAD_IDX,
                self.UNK_TOKEN: self.UNK_IDX,
                self.CLS_TOKEN: self.CLS_IDX,
                self.SEP_TOKEN: self.SEP_IDX,
                self.MASK_TOKEN: self.MASK_IDX,
            }

        self.ids_to_tokens: Dict[int, str] = {v: k for k, v in self.vocab.items()}

    def __len__(self) -> int:
        return len(self.vocab)

    def add_tokens(self, tokens: List[str]) -> int:
        """Adds new unique tokens to the vocabulary, returning number of added words."""
        added = 0
        for tok in tokens:
            t = tok.lower() if self.lowercase else tok
            if t not in self.vocab:
                new_idx = len(self.vocab)
                self.vocab[t] = new_idx
                self.ids_to_tokens[new_idx] = t
                added += 1
        return added

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenizes text into words and subwords.
        """
        if not text or not text.strip():
            return []

        words = self.word_tokenizer.tokenize(text)
        subwords: List[str] = []

        for word in words:
            # If word is in vocab, use directly
            if word in self.vocab:
                subwords.append(word)
                continue

            # Greedy longest-match subword chunking
            start = 0
            word_len = len(word)
            matched_any = False

            while start < word_len:
                end = word_len
                cur_substr = None
                while end > start:
                    piece = word[start:end]
                    if start > 0:
                        piece = "##" + piece
                    if piece in self.vocab:
                        cur_substr = piece
                        break
                    end -= 1

                if cur_substr is None:
                    # Unrecognized piece -> UNK
                    subwords.append(self.UNK_TOKEN)
                    matched_any = True
                    break
                else:
                    subwords.append(cur_substr)
                    start = end
                    matched_any = True

            if not matched_any:
                subwords.append(self.UNK_TOKEN)

        return subwords

    def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
        """Maps tokens to vocabulary integer IDs with UNK fallback."""
        return [self.vocab.get(tok, self.UNK_IDX) for tok in tokens]

    def convert_ids_to_tokens(self, ids: List[int]) -> List[str]:
        """Maps integer IDs back to string tokens."""
        return [self.ids_to_tokens.get(i, self.UNK_TOKEN) for i in ids]

    def encode_plus(
        self,
        text: str,
        text_pair: Optional[str] = None,
        max_length: Optional[int] = None,
        padding: Union[bool, str] = True,
        truncation: bool = True,
        return_tensors: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Encodes a text or pair into input_ids, attention_mask, and token_type_ids:
            Format: [CLS] + text + [SEP] (+ text_pair + [SEP])
        """
        limit = max_length if max_length is not None else self.max_len
        tokens_a = self.tokenize(text)

        tokens_b: Optional[List[str]] = None
        if text_pair is not None:
            tokens_b = self.tokenize(text_pair)

        # Truncation logic preserving [CLS] and [SEP]
        if truncation:
            if tokens_b is None:
                # Max tokens allowed for text_a is limit - 2 (for [CLS] and [SEP])
                max_tokens = max(0, limit - 2)
                tokens_a = tokens_a[:max_tokens]
            else:
                # Max tokens allowed is limit - 3 (for [CLS], [SEP], [SEP])
                max_tokens = max(0, limit - 3)
                while len(tokens_a) + len(tokens_b) > max_tokens:
                    if len(tokens_a) > len(tokens_b):
                        tokens_a.pop()
                    else:
                        tokens_b.pop()

        # Build full token list and segment IDs
        all_tokens = [self.CLS_TOKEN] + tokens_a + [self.SEP_TOKEN]
        token_type_ids = [0] * len(all_tokens)

        if tokens_b is not None:
            b_tokens = tokens_b + [self.SEP_TOKEN]
            all_tokens.extend(b_tokens)
            token_type_ids.extend([1] * len(b_tokens))

        input_ids = self.convert_tokens_to_ids(all_tokens)
        attention_mask = [1] * len(input_ids)

        # Padding logic
        if padding and len(input_ids) < limit:
            pad_len = limit - len(input_ids)
            input_ids.extend([self.PAD_IDX] * pad_len)
            attention_mask.extend([0] * pad_len)
            token_type_ids.extend([0] * pad_len)

        result: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }

        if return_tensors == "pt":
            result["input_ids"] = torch.tensor([input_ids], dtype=torch.long)
            result["attention_mask"] = torch.tensor([attention_mask], dtype=torch.long)
            result["token_type_ids"] = torch.tensor([token_type_ids], dtype=torch.long)

        return result

    def batch_encode(
        self,
        texts: List[str],
        text_pairs: Optional[List[str]] = None,
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: Optional[str] = "pt"
    ) -> Dict[str, Any]:
        """
        Batch encodes a list of texts into synchronized 2D tensors.
        """
        if not texts:
            raise ValueError("texts list cannot be empty.")
        if text_pairs is not None and len(text_pairs) != len(texts):
            raise ValueError(
                f"text_pairs length ({len(text_pairs)}) must match texts length ({len(texts)})"
            )

        limit = max_length if max_length is not None else self.max_len
        all_input_ids: List[List[int]] = []
        all_attention_mask: List[List[int]] = []
        all_token_type_ids: List[List[int]] = []

        for i, text in enumerate(texts):
            pair = text_pairs[i] if text_pairs is not None else None
            enc = self.encode_plus(
                text=text,
                text_pair=pair,
                max_length=limit,
                padding=padding,
                truncation=truncation,
                return_tensors=None
            )
            all_input_ids.append(enc["input_ids"])
            all_attention_mask.append(enc["attention_mask"])
            all_token_type_ids.append(enc["token_type_ids"])

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(all_input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(all_attention_mask, dtype=torch.long),
                "token_type_ids": torch.tensor(all_token_type_ids, dtype=torch.long),
            }

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "token_type_ids": all_token_type_ids,
        }


class PretrainedTokenizerWrapper:
    """
    Unified manager for BERT tokenization.
    Delegates to Hugging Face AutoTokenizer when requested and available locally,
    or transparently utilizes OfflineBERTTokenizer.
    """

    def __init__(
        self,
        model_name_or_path: str = "offline",
        use_hf: bool = False,
        max_len: int = 128
    ):
        self.model_name_or_path = model_name_or_path
        self.use_hf = use_hf
        self.max_len = max_len

        if use_hf:
            if not is_transformers_available():
                raise TransformersNotAvailableError()
            
            # When use_hf is True, verify local presence before attempting load
            local_path = Path(model_name_or_path)
            if not local_path.exists():
                raise PretrainedModelNotFoundError(model_name_or_path, str(local_path))

            from transformers import AutoTokenizer  # type: ignore
            try:
                self.hf_tokenizer = AutoTokenizer.from_pretrained(
                    str(local_path),
                    local_files_only=True
                )
            except Exception as e:
                raise PretrainedModelNotFoundError(model_name_or_path, str(e))
        else:
            self.hf_tokenizer = None
            self.offline_tokenizer = OfflineBERTTokenizer(max_len=max_len)

    def encode(
        self,
        text: str,
        text_pair: Optional[str] = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: str = "pt"
    ) -> Dict[str, Any]:
        """Encodes single text or text pair."""
        if self.hf_tokenizer is not None:
            return self.hf_tokenizer(
                text,
                text_pair,
                padding=padding,
                truncation=truncation,
                max_length=self.max_len,
                return_tensors=return_tensors
            )
        return self.offline_tokenizer.encode_plus(
            text,
            text_pair=text_pair,
            max_length=self.max_len,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )

    def batch_encode(
        self,
        texts: List[str],
        text_pairs: Optional[List[str]] = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: str = "pt"
    ) -> Dict[str, Any]:
        """Encodes a batch of texts."""
        if self.hf_tokenizer is not None:
            return self.hf_tokenizer(
                texts,
                text_pairs,
                padding=padding,
                truncation=truncation,
                max_length=self.max_len,
                return_tensors=return_tensors
            )
        return self.offline_tokenizer.batch_encode(
            texts,
            text_pairs=text_pairs,
            max_length=self.max_len,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )

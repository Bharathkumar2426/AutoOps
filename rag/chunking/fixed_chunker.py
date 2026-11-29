"""fixed_chunker.py - Fixed Size Text Chunker.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- FixedSizeChunker: Splits text into fixed size windows with configurable overlap,
  supporting character-based and word-based chunking.
"""

from typing import List, Dict, Any, Optional
import math

from rag.chunking.base import BaseChunker, InvalidChunkingParameterError
from rag.chunking.models import Chunk


class FixedSizeChunker(BaseChunker):
    """
    Fixed-size window chunker.
    
    Supports:
    - mode="char" (character count based)
    - mode="word" (word token count based)
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        mode: str = "char",
    ) -> None:
        if mode not in ("char", "word"):
            raise InvalidChunkingParameterError(
                f"mode must be 'char' or 'word', got '{mode}'"
            )
        self.mode = mode
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def split_text(
        self,
        text: str,
        document_id: Optional[str] = None,
        source_path: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Chunk]:
        """Splits text into fixed size chunks."""
        if not text or not text.strip():
            return []

        doc_id = document_id or "doc_inline"
        meta = (metadata or {}).copy()

        if self.mode == "char":
            return self._split_by_char(text, doc_id, source_path, meta)
        else:
            return self._split_by_word(text, doc_id, source_path, meta)

    def _split_by_char(
        self,
        text: str,
        document_id: str,
        source_path: str,
        metadata: Dict[str, Any],
    ) -> List[Chunk]:
        """Splits text by character windows."""
        text_len = len(text)
        if text_len <= self.chunk_size:
            # Short document: single chunk
            chunk = Chunk.create(
                document_id=document_id,
                text=text,
                chunk_index=0,
                total_chunks=1,
                start_char=0,
                end_char=text_len,
                metadata=metadata,
                source_path=source_path,
            )
            return [chunk]

        stride = self.chunk_size - self.chunk_overlap
        raw_chunks = []
        start = 0

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunk_slice = text[start:end]
            if chunk_slice.strip():
                raw_chunks.append((chunk_slice, start, end))
            start += stride
            if start >= text_len:
                break

        total = len(raw_chunks)
        chunks: List[Chunk] = []
        for i, (chunk_text, s_char, e_char) in enumerate(raw_chunks):
            chunks.append(
                Chunk.create(
                    document_id=document_id,
                    text=chunk_text,
                    chunk_index=i,
                    total_chunks=total,
                    start_char=s_char,
                    end_char=e_char,
                    metadata=metadata,
                    source_path=source_path,
                )
            )
        return chunks

    def _split_by_word(
        self,
        text: str,
        document_id: str,
        source_path: str,
        metadata: Dict[str, Any],
    ) -> List[Chunk]:
        """Splits text by word windows."""
        words = text.split()
        total_words = len(words)
        if total_words == 0:
            return []

        if total_words <= self.chunk_size:
            return [
                Chunk.create(
                    document_id=document_id,
                    text=text,
                    chunk_index=0,
                    total_chunks=1,
                    start_char=0,
                    end_char=len(text),
                    token_count=total_words,
                    metadata=metadata,
                    source_path=source_path,
                )
            ]

        stride = self.chunk_size - self.chunk_overlap
        raw_chunks = []
        start_idx = 0

        while start_idx < total_words:
            end_idx = min(start_idx + self.chunk_size, total_words)
            slice_words = words[start_idx:end_idx]
            chunk_text = " ".join(slice_words)
            raw_chunks.append((chunk_text, len(slice_words)))
            start_idx += stride
            if start_idx >= total_words:
                break

        total = len(raw_chunks)
        chunks: List[Chunk] = []
        current_offset = 0

        for i, (chunk_text, word_count) in enumerate(raw_chunks):
            # Locate approximate character offsets in source text
            pos = text.find(chunk_text[:30], current_offset)
            if pos == -1:
                pos = current_offset
            s_char = pos
            e_char = s_char + len(chunk_text)
            current_offset = max(current_offset, s_char)

            chunks.append(
                Chunk.create(
                    document_id=document_id,
                    text=chunk_text,
                    chunk_index=i,
                    total_chunks=total,
                    start_char=s_char,
                    end_char=e_char,
                    token_count=word_count,
                    metadata=metadata,
                    source_path=source_path,
                )
            )
        return chunks

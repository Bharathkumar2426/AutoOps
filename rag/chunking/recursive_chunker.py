"""recursive_chunker.py - Recursive Hierarchical Character Chunker.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- RecursiveCharacterChunker: Recursively splits text along hierarchical separators
  (paragraphs, newlines, sentences, words, characters) while attempting to keep
  semantically related pieces together up to chunk_size with chunk_overlap.
- Preconfigured language separator presets for Python, Markdown, JSON, YAML, etc.
"""

from typing import List, Dict, Any, Optional
import re

from rag.chunking.base import BaseChunker, InvalidChunkingParameterError
from rag.chunking.models import Chunk


# Language-specific separator presets
LANGUAGE_SEPARATORS: Dict[str, List[str]] = {
    "python": [
        "\nclass ",
        "\ndef ",
        "\n    def ",
        "\n\n",
        "\n",
        " ",
        "",
    ],
    "markdown": [
        "\n# ",
        "\n## ",
        "\n### ",
        "\n#### ",
        "\n\n",
        "\n",
        " ",
        "",
    ],
    "json": [
        "\n  },",
        "\n  ],",
        "\n",
        " ",
        "",
    ],
    "yaml": [
        "\n---",
        "\n- ",
        "\n\n",
        "\n",
        " ",
        "",
    ],
    "generic": [
        "\n\n",
        "\n",
        ". ",
        "? ",
        "! ",
        "; ",
        " ",
        "",
    ],
}


class RecursiveCharacterChunker(BaseChunker):
    """
    Hierarchical recursive text chunker.
    
    Splits text recursively using an ordered hierarchy of separators, merging splits
    until chunk_size is reached, preserving overlap.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
        language: Optional[str] = None,
        keep_separators: bool = True,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.keep_separators = keep_separators
        self.language = language

        if separators is not None:
            self.separators = separators
        elif language and language.lower() in LANGUAGE_SEPARATORS:
            self.separators = LANGUAGE_SEPARATORS[language.lower()]
        else:
            self.separators = LANGUAGE_SEPARATORS["generic"]

    def split_text(
        self,
        text: str,
        document_id: Optional[str] = None,
        source_path: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Chunk]:
        """Recursively splits text into chunks."""
        if not text or not text.strip():
            return []

        doc_id = document_id or "doc_inline"
        meta = (metadata or {}).copy()

        # If document already fits within chunk_size, return directly
        if len(text) <= self.chunk_size:
            return [
                Chunk.create(
                    document_id=doc_id,
                    text=text,
                    chunk_index=0,
                    total_chunks=1,
                    start_char=0,
                    end_char=len(text),
                    metadata=meta,
                    source_path=source_path,
                )
            ]

        # Recursive split into pieces
        raw_pieces = self._split_recursive(text, self.separators)
        # Merge pieces into chunks adhering to chunk_size and chunk_overlap
        chunk_texts = self._merge_pieces(raw_pieces)

        if not chunk_texts:
            return []

        total = len(chunk_texts)
        chunks: List[Chunk] = []
        current_offset = 0

        for i, c_text in enumerate(chunk_texts):
            # Compute start and end offsets
            pos = text.find(c_text[:30], current_offset)
            if pos == -1:
                pos = current_offset
            s_char = pos
            e_char = s_char + len(c_text)
            current_offset = s_char

            chunks.append(
                Chunk.create(
                    document_id=doc_id,
                    text=c_text,
                    chunk_index=i,
                    total_chunks=total,
                    start_char=s_char,
                    end_char=e_char,
                    metadata=meta,
                    source_path=source_path,
                )
            )

        return chunks

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively breaks text down using the separator list."""
        if not separators:
            return [text]

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            # Character by character fallback
            return list(text)

        if separator in text:
            splits = text.split(separator)
            pieces: List[str] = []
            for i, split in enumerate(splits):
                if not split and i > 0 and i < len(splits) - 1:
                    continue
                # If keep_separators is True and not at the last split, re-attach separator
                part = split
                if self.keep_separators and i < len(splits) - 1:
                    part += separator

                if len(part) > self.chunk_size and remaining_separators:
                    pieces.extend(self._split_recursive(part, remaining_separators))
                elif part:
                    pieces.append(part)
            return pieces
        else:
            return self._split_recursive(text, remaining_separators)

    def _merge_pieces(self, pieces: List[str]) -> List[str]:
        """
        Merges small pieces together up to chunk_size, carrying over overlap.
        """
        merged_chunks: List[str] = []
        current_chunk: List[str] = []
        current_len = 0

        for piece in pieces:
            piece_len = len(piece)
            if current_len + piece_len > self.chunk_size and current_chunk:
                chunk_str = "".join(current_chunk).strip()
                if chunk_str:
                    merged_chunks.append(chunk_str)

                # Overlap logic: keep trailing pieces from current_chunk up to chunk_overlap
                overlap_pieces: List[str] = []
                overlap_len = 0
                for rev_p in reversed(current_chunk):
                    if overlap_len + len(rev_p) <= self.chunk_overlap:
                        overlap_pieces.insert(0, rev_p)
                        overlap_len += len(rev_p)
                    else:
                        break
                current_chunk = overlap_pieces
                current_len = overlap_len

            current_chunk.append(piece)
            current_len += piece_len

        if current_chunk:
            final_str = "".join(current_chunk).strip()
            if final_str:
                merged_chunks.append(final_str)

        return merged_chunks

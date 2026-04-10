from __future__ import annotations

import math
import re
from typing import Pattern


class FixedSizeChunker:
    """
    Split text into fixed-size chunks with optional overlap.

    Rules:
        - Each chunk is at most chunk_size characters long.
        - Consecutive chunks share overlap characters.
        - The last chunk contains whatever remains.
        - If text is shorter than chunk_size, return [text].
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size]
            chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker:
    """
    Split text into chunks of at most max_sentences_per_chunk sentences.

    Sentence detection: split on ". ", "! ", "? " or ".\n".
    Strip extra whitespace from each chunk.
    """

    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if not sentences:
            return []

        chunks: list[str] = []
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            group = sentences[i : i + self.max_sentences_per_chunk]
            chunks.append(" ".join(group))
        return chunks


class RecursiveChunker:
    """
    Recursively split text using separators in priority order.

    Default separator priority:
        ["\n\n", "\n", ". ", " ", ""]
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, separators: list[str] | None = None, chunk_size: int = 500) -> None:
        self.separators = self.DEFAULT_SEPARATORS if separators is None else list(separators)
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        return self._split(text, list(self.separators))

    def _split(self, current_text: str, remaining_separators: list[str]) -> list[str]:
        if len(current_text) <= self.chunk_size:
            return [current_text] if current_text else []

        if not remaining_separators:
            return [
                current_text[i : i + self.chunk_size]
                for i in range(0, len(current_text), self.chunk_size)
            ]

        separator = remaining_separators[0]
        rest = remaining_separators[1:]

        if separator == "":
            return [
                current_text[i : i + self.chunk_size]
                for i in range(0, len(current_text), self.chunk_size)
            ]

        parts = current_text.split(separator)
        result: list[str] = []
        buffer = ""

        for part in parts:
            candidate = part if not buffer else buffer + separator + part
            if len(candidate) <= self.chunk_size:
                buffer = candidate
                continue

            if buffer:
                result.append(buffer)
                buffer = ""

            if len(part) <= self.chunk_size:
                buffer = part
            else:
                result.extend(self._split(part, rest))

        if buffer:
            result.append(buffer)
        return result


class SectionAwareChunker:
    """
    Split text into chunks by detected section headers.

    Designed for structured documents that use numbered sections such as:
      - "1.", "2.1", "2.1.1"  (Arabic-numeral outline, common in VinFast manuals)
      - "I.", "II.", "III."  (Roman-numeral, common in warranty / governance docs)
      - Lines in ALL-CAPS that act as major section headers

    Rules:
      - A line is treated as a section boundary if it matches any header pattern.
      - Consecutive sections whose combined length is < min_chunk_size are merged
        so very short sections (e.g. single-word headings) don't become isolated chunks.
      - If a single section exceeds max_chunk_size it is further split with
        FixedSizeChunker to keep embeddings tractable.
      - If no section headers are found the entire text is returned as one chunk.
    """

    # Matches lines that look like section numbers
    _SECTION_PATTERNS: list[Pattern[str]] = [
        # Arabic outline: "1.", "2.1", "3.1.2", "10." etc.
        re.compile(r"^\s*\d+(\.\d+)*\.?\s+\S"),
        # Roman numerals: "I.", "II.", "III.", "IV.", "V." etc.
        re.compile(r"^\s*(?:I{1,3}|I?V|VI{0,3}|I?X|XI{0,3})\s*\.\s+\S", re.IGNORECASE),
        # ALL-CAPS heading (≥ 4 chars, no lowercase)
        re.compile(r"^\s*[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ự]{4,}(?:[\s\-][A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ự]+)*\s*$"),
    ]

    def __init__(
        self,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1000,
    ) -> None:
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self._overflow_chunker = FixedSizeChunker(
            chunk_size=max_chunk_size, overlap=max_chunk_size // 10
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []

        lines = text.splitlines(keepends=True)
        sections = self._split_into_sections(lines)

        if not sections:
            return [text] if text.strip() else []

        # Merge tiny adjacent sections
        merged = self._merge_small_sections(sections)

        # Split oversized sections
        result: list[str] = []
        for section in merged:
            section = section.strip()
            if not section:
                continue
            if len(section) > self.max_chunk_size:
                result.extend(self._overflow_chunker.chunk(section))
            else:
                result.append(section)

        return result if result else [text]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _is_header(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        return any(p.match(stripped) for p in self._SECTION_PATTERNS)

    def _split_into_sections(self, lines: list[str]) -> list[str]:
        """Group lines into sections; each new header starts a new section."""
        sections: list[str] = []
        current: list[str] = []

        for line in lines:
            if self._is_header(line) and current:
                sections.append("".join(current))
                current = [line]
            else:
                current.append(line)

        if current:
            sections.append("".join(current))

        return sections

    def _merge_small_sections(self, sections: list[str]) -> list[str]:
        """Merge adjacent sections until each reaches min_chunk_size."""
        merged: list[str] = []
        buffer = ""

        for section in sections:
            if not buffer:
                buffer = section
            elif len(buffer) < self.min_chunk_size:
                buffer += "\n" + section
            else:
                merged.append(buffer)
                buffer = section

        if buffer:
            merged.append(buffer)

        return merged


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Returns 0.0 if either vector has zero magnitude.
    """
    norm_a = math.sqrt(_dot(vec_a, vec_a))
    norm_b = math.sqrt(_dot(vec_b, vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return _dot(vec_a, vec_b) / (norm_a * norm_b)


class ChunkingStrategyComparator:
    """Run all built-in chunking strategies and compare their results."""

    def compare(self, text: str, chunk_size: int = 200) -> dict:
        strategies = {
            "fixed_size": FixedSizeChunker(chunk_size=chunk_size, overlap=0).chunk(text),
            "by_sentences": SentenceChunker(max_sentences_per_chunk=3).chunk(text),
            "recursive": RecursiveChunker(chunk_size=chunk_size).chunk(text),
            "section_aware": SectionAwareChunker(
                min_chunk_size=100, max_chunk_size=max(chunk_size, 400)
            ).chunk(text),
        }

        result: dict = {}
        for name, chunks in strategies.items():
            count = len(chunks)
            avg_length = sum(len(c) for c in chunks) / count if count else 0.0
            result[name] = {
                "count": count,
                "avg_length": avg_length,
                "chunks": chunks,
            }
        return result

"""
Simple character-based text chunker.

Splits text into overlapping windows:
  - chunk_size  = 1000 characters
  - overlap     = 200 characters
"""

from __future__ import annotations

from typing import Any

from app.config import settings


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Split a string into overlapping character chunks."""
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    if not text or not text.strip():
        return []

    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap  # how far we advance each time

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step

    return chunks


def chunk_sections(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Chunk a list of document sections.

    Input:  [{"text": "...", "source": "a.pdf", "page": 1}, ...]
    Output: [{"text": "...", "source": "a.pdf", "page": 1, "chunk_id": 0}, ...]
    """
    results: list[dict[str, Any]] = []
    chunk_id = 0

    for section in sections:
        pieces = chunk_text(section["text"])
        for piece in pieces:
            results.append(
                {
                    "text": piece,
                    "source": section.get("source", "unknown"),
                    "page": section.get("page", 0),
                    "chunk_id": chunk_id,
                }
            )
            chunk_id += 1

    return results

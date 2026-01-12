from __future__ import annotations
from typing import List, Dict
import re

def clean_text(t: str) -> str:
    t = t.replace("\r", "")
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t

def split_into_chunks(text: str, chunk_size: int = 900, overlap: int = 120) -> List[str]:
    """Simple character-based chunker (works well enough for this project)."""
    text = clean_text(text)
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks

def safe_json_extract(text: str) -> str:
    """Extract the first JSON object/array from a text response if present."""
    # Try to find a JSON block between braces
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()

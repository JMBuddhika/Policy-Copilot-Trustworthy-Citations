import re
from typing import List, Tuple

def split_sentences(text: str) -> List[str]:
    pieces = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9(])', text.strip())
    return [p.strip() for p in pieces if p.strip()]

def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> List[str]:
    sents = split_sentences(text)
    chunks = []
    cur = []
    cur_len = 0
    for s in sents:
        if cur_len + len(s) > chunk_size and cur:
            chunks.append(" ".join(cur))
            ov = []
            l = 0
            for rs in reversed(cur):
                ov.append(rs)
                l += len(rs)
                if l >= overlap:
                    break
            cur = list(reversed(ov))
            cur_len = sum(len(x) for x in cur)
        cur.append(s)
        cur_len += len(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks

def sentences_with_offsets(text: str) -> List[Tuple[str, Tuple[int, int]]]:
    spans = []
    start = 0
    for s in split_sentences(text):
        idx = text.find(s, start)
        if idx < 0:
            idx = start
        end = idx + len(s)
        spans.append((s, (idx, end)))
        start = end
    return spans

import os
import json
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from typing import List, Dict, Tuple
from pathlib import Path
from sentence_transformers import SentenceTransformer
from .textutils import chunk_text
from .config import settings

class HybridIndex:
    def __init__(self):
        self.embed = SentenceTransformer(settings.EMBED_MODEL)
        self.bm25 = None
        self.faiss_index = None
        self.texts: List[str] = []
        self.metadatas: List[Dict] = []

    def build_from_dir(self, dir_path: str):
        p = Path(dir_path)
        docs = []
        for f in p.glob("**/*"):
            if not f.is_file(): 
                continue
            if f.suffix.lower() not in [".txt", ".md", ".rtf", ".html", ".htm"]:
                continue
            raw = f.read_text(encoding="utf-8", errors="ignore")
            chunks = chunk_text(raw, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
            for i, ch in enumerate(chunks):
                docs.append((ch, {"path": str(f), "chunk_id": i, "title": f.name}))
        self._fit(docs)

    def _fit(self, docs: List[Tuple[str, Dict]]):
        self.texts = [t for t, _ in docs]
        self.metadatas = [m for _, m in docs]

        tokenized = [t.split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)

        vecs = self.embed.encode(self.texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
        dim = vecs.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(vecs.astype(np.float32))
        Path(settings.INDEX_DIR).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, os.path.join(settings.INDEX_DIR, "dense.index"))
        with open(os.path.join(settings.INDEX_DIR, "store.json"), "w", encoding="utf-8") as f:
            json.dump({"texts": self.texts, "metadatas": self.metadatas}, f, ensure_ascii=False)

    def load(self):
        with open(os.path.join(settings.INDEX_DIR, "store.json"), "r", encoding="utf-8") as f:
            store = json.load(f)
        self.texts = store["texts"]
        self.metadatas = store["metadatas"]

        tokenized = [t.split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)

        self.embed = SentenceTransformer(settings.EMBED_MODEL)
        self.faiss_index = faiss.read_index(os.path.join(settings.INDEX_DIR, "dense.index"))

    def _bm25_search(self, q: str, k: int) -> List[Tuple[int, float]]:
        scores = self.bm25.get_scores(q.split())
        idxs = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idxs]

    def _dense_search(self, q: str, k: int) -> List[Tuple[int, float]]:
        qvec = self.embed.encode([q], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        sims, idxs = self.faiss_index.search(qvec, k)
        return [(int(i), float(s)) for i, s in zip(idxs[0], sims[0])]

    def rrf_fuse(self, q: str):
        bm = self._bm25_search(q, settings.TOP_K_BM25)
        dn = self._dense_search(q, settings.TOP_K_DENSE)
        rank_map = {}
        for rank, (i, _) in enumerate(bm, start=1):
            rank_map.setdefault(i, 0.0)
            rank_map[i] += 1.0 / (settings.RRF_K + rank)
        for rank, (i, _) in enumerate(dn, start=1):
            rank_map.setdefault(i, 0.0)
            rank_map[i] += 1.0 / (settings.RRF_K + rank)
        fused = sorted(rank_map.items(), key=lambda x: -x[1])[:settings.FUSION_K]
        return fused

    def fetch(self, idxs: List[int]) -> List[Dict]:
        return [{"text": self.texts[i], "meta": self.metadatas[i]} for i in idxs]

from typing import List, Dict
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.inference_mode()
    def rerank(self, query: str, passages: List[Dict], top_k: int = 6) -> List[Dict]:
        pairs = [(query, p["text"]) for p in passages]
        toks = self.tokenizer.batch_encode_plus(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)
        toks = {k: v.to(self.device) for k, v in toks.items()}
        logits = self.model(**toks).logits.view(-1)
        scores = logits.detach().cpu().tolist()
        ranked = sorted(zip(passages, scores), key=lambda x: -x[1])[:top_k]
        return [{"text": p["text"], "meta": p["meta"], "score": s} for (p, s) in ranked]

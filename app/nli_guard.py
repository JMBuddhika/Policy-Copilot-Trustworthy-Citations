# app/nli_guard.py
from typing import List
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch.nn.functional as F

class NLIGuard:
    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base", device: str | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        id2label = getattr(self.model.config, "id2label", None) or {0: "contradiction", 1: "neutral", 2: "entailment"}
        self.id2label = {int(k): str(v).lower() for k, v in id2label.items()}
        self.contra_indices = [i for i, name in self.id2label.items() if "contradiction" in name]
        if not self.contra_indices:
            self.contra_indices = [0]

    @torch.inference_mode()
    def contradiction_prob(self, hypothesis: str, premises: List[str]) -> float:
        # Coerce to safe strings and skip empties
        hyp = "" if hypothesis is None else str(hypothesis)
        max_p = 0.0
        for p in premises or []:
            prem = "" if p is None else str(p)
            if not prem.strip() or not hyp.strip():
                continue
            toks = self.tokenizer(
                prem, hyp,
                truncation=True,
                padding=False,          # single pair → no need to pad
                return_tensors="pt",
                max_length=512,
            )
            toks = {k: v.to(self.device) for k, v in toks.items()}
            logits = self.model(**toks).logits
            probs = F.softmax(logits, dim=-1)[0].detach().cpu()
            cprob = float(probs[self.contra_indices].sum().item())
            max_p = max(max_p, cprob)
        return float(max_p)

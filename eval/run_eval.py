import os, json, time, statistics as stats
from pathlib import Path
import requests
from dataclasses import dataclass, asdict
from typing import List, Dict

API = os.getenv("API_URL", "http://127.0.0.1:8000")
PRICE_IN = float(os.getenv("PRICE_IN_PER_1K", "0"))
PRICE_OUT = float(os.getenv("PRICE_OUT_PER_1K", "0"))

@dataclass
class OneResult:
    qid: str
    variant: str  # "with_reranker" | "no_reranker"
    correct_p1: int
    attr_acc: int
    contrad: int
    latency_ms: float
    cost_usd: float

def call_api(question: str, use_reranker: bool):
    t0 = time.perf_counter()
    r = requests.post(f"{API}/ask", json={"query": question, "use_reranker": use_reranker}, timeout=120)
    t1 = time.perf_counter()
    r.raise_for_status()
    out = r.json()
    out["_latency_ms"] = (t1 - t0) * 1000.0

    # usage might be attached; otherwise zero
    usage = out.get("usage", {})
    in_toks = usage.get("input_tokens", 0)
    out_toks = usage.get("output_tokens", 0)
    cost = (in_toks/1000.0)*PRICE_IN + (out_toks/1000.0)*PRICE_OUT
    out["_cost_usd"] = cost
    return out

def precision_at_1(answer: str, gold_contains: List[str]) -> int:
    # heuristic correctness check
    norm = answer.lower()
    return int(any(snippet.lower() in norm for snippet in gold_contains))

def attribution_accuracy(citations: List[Dict], gold_doc_titles: List[str]) -> int:
    # credit if the first cited source title matches any gold title
    if not citations:
        return 0
    first = citations[0]["meta"].get("title","").lower()
    golds = [g.lower() for g in gold_doc_titles]
    return int(any(g in first for g in golds))

def contradiction_rate(contrad_prob: float, thresh: float = 0.5) -> int:
    return int(contrad_prob > thresh)

def evaluate(dataset_path: str, variant: str, use_reranker: bool) -> List[OneResult]:
    rows = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            out = call_api(ex["question"], use_reranker=use_reranker)
            rows.append(
                OneResult(
                    qid=ex["id"],
                    variant=variant,
                    correct_p1=precision_at_1(out["answer"], ex["gold_contains"]),
                    attr_acc=attribution_accuracy(out["citations"], ex["gold_doc_titles"]),
                    contrad=contradiction_rate(out["contrad_prob"]),
                    latency_ms=out["_latency_ms"],
                    cost_usd=out["_cost_usd"],
                )
            )
    return rows

def summarize(rows: List[OneResult]) -> Dict:
    if not rows:
        return {}
    acc_p1 = sum(r.correct_p1 for r in rows)/len(rows)
    attr = sum(r.attr_acc for r in rows)/len(rows)
    contrad = sum(r.contrad for r in rows)/len(rows)
    p95 = stats.quantiles([r.latency_ms for r in rows], n=20)[18]  # ~p95
    avg_cost = sum(r.cost_usd for r in rows)/len(rows)
    return {
        "Precision@1": round(acc_p1, 3),
        "Attribution_Accuracy": round(attr, 3),
        "Contradiction_Rate": round(contrad, 3),
        "P95_Latency_ms": round(p95, 1),
        "Avg_Cost_USD": round(avg_cost, 5),
        "n": len(rows),
    }

def main():
    ds = str(Path(__file__).with_name("dataset.jsonl"))
    with_r = evaluate(ds, "with_reranker", True)
    no_r = evaluate(ds, "no_reranker", False)

    # Save row-level CSVs
    import csv
    out_dir = Path(__file__).with_name("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag, rows in [("with_reranker", with_r), ("no_reranker", no_r)]:
        with open(out_dir/f"{tag}.csv","w",newline="",encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
            w.writeheader()
            for r in rows:
                w.writerow(asdict(r))

    # Print leaderboard
    sw = summarize(with_r)
    sn = summarize(no_r)
    print("\n=== Leaderboard ===")
    print("Metric                 With Reranker   No Reranker")
    for k in ["Precision@1","Attribution_Accuracy","Contradiction_Rate","P95_Latency_ms","Avg_Cost_USD"]:
        print(f"{k:22} {str(sw[k]).rjust(13)}   {str(sn[k]).rjust(12)}")

if __name__ == "__main__":
    main()

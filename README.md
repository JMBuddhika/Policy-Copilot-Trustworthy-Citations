# Policy Copilot — Trustworthy Citations (Groq + RRF + Reranker + NLI)

![alt text](image.png)

Answer policy/compliance questions with **inline, verifiable citations**, a **hybrid retriever** (BM25 + dense + RRF), an optional **cross-encoder reranker**, and an **NLI guardrail** to flag contradictions. Comes with a **side-by-side demo** (with/without reranker) and an **evaluation harness** (Precision@1, Attribution Accuracy, Contradiction Rate, latency, cost).

> Built for realism: clean FastAPI service, optional Streamlit UI, `uv` package manager, and reproducible evals.

---

## ✨ Features

* **Hybrid Retrieval:** BM25 + FAISS dense + **RRF fusion**
* **Reranker (optional):** `BAAI/bge-reranker-base` (can swap models)
* **Inline citations:** `[S1]`, `[S2]` with matching source panes
* **Hallucination veto:** NLI (`cross-encoder/nli-deberta-v3-base`) reports contradiction probability
* **Eval harness:** Leaderboard for **P@1**, **Attribution Accuracy**, **Contradiction Rate**, **p95 latency**, **$/answer**
* **Side-by-side demo:** Compare answers **with vs without** reranker + **highlighted snippets**
* **uv-first**: fast, deterministic installs

---

## 🗂️ Project Structure

```
policy-copilot/
├─ app/
│  ├─ service.py         # FastAPI app (ingest, ask, health, ping)
│  ├─ retriever.py       # BM25 + FAISS + RRF
│  ├─ reranker.py        # Cross-encoder reranker
│  ├─ nli_guard.py       # Robust NLI contradiction detector
│  ├─ llm.py             # Groq chat wrapper (citations)
│  ├─ textutils.py       # chunking / sentence utils
│  └─ config.py          # settings (env-driven)
├─ ui/
│  ├─ app.py             # 1-page Streamlit UI
│  └─ demo_compare.py    # side-by-side with/without reranker + snippet viewer
├─ eval/
│  ├─ dataset.jsonl      # your QA set (jsonl)
│  └─ run_eval.py        # runs leaderboard + CSVs
├─ data/
│  └─ sample/            # sample policy docs (md/txt/html)
├─ .streamlit/secrets.toml
├─ .env.example
├─ .env                  # (you add your real key)
└─ pyproject.toml
```

---

## ⚙️ Requirements

* Python 3.10+
* [uv](https://docs.astral.sh/uv/) (recommended)
* Internet on first run to download HF models

---

## 🔐 Environment

Copy and edit `.env`:

```
GROQ_API_KEY=your_key_here
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANK_MODEL=BAAI/bge-reranker-base
NLI_MODEL=cross-encoder/nli-deberta-v3-base
LLM_MODEL=llama-3.3-70b-versatile

# Optional for cost reporting in evals (set to your provider pricing)
PRICE_IN_PER_1K=0.0
PRICE_OUT_PER_1K=0.0
```

> Streamlit UI can read `API_URL` from `.streamlit/secrets.toml`:
>
> ```
> [general]
> API_URL = "http://127.0.0.1:8000"
> ```

---

## 🚀 Quickstart

```bash
# 1) Ingest (build the index)
uv run python -m app.ingest

# 2) Start API
uv run uvicorn app.service:app --reload --port 8000

# 3) Optional: start Streamlit UI
uv run streamlit run ui/app.py
```

Open: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)  (interactive API)

Health checks:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/debug/ping
```

---

## 📡 API

### `POST /ask`

**Body**

```json
{
  "query": "When must conflicts of interest be reported?",
  "use_reranker": true
}
```

**Response (abridged)**

```json
{
  "answer": "Conflicts must be reported within 7 days [S1].",
  "citations": [{"id":"S1","meta":{"title":"policy_code_of_conduct.md"},"score":0.71,"text":"..."}],
  "contrad_prob": 0.03
}
```

### `POST /ingest`

(Re)builds index from `data/sample` (or `app/config.py:DATA_DIR`).

---

## 🧪 Evaluation Harness

### Dataset format (`eval/dataset.jsonl`)

One JSON object per line:

```json
{"id":"q1","question":"When must conflicts of interest be reported?","gold_doc_titles":["policy_code_of_conduct.md"],"gold_contains":["7 days","conflicts of interest"]}
{"id":"q2","question":"Are passwords length requirements and MFA mandatory?","gold_doc_titles":["policy_security.md"],"gold_contains":["14","MFA"]}
{"id":"q3","question":"How fast must we honor data deletion requests?","gold_doc_titles":["policy_privacy.md"],"gold_contains":["30 days"]}
```

* `gold_doc_titles`: acceptable source filenames
* `gold_contains`: substrings that must appear in a correct answer

### Run the leaderboard

```bash
uv run python eval/run_eval.py
```

Outputs:

* Terminal leaderboard (with/without reranker)
* CSVs at `eval/results/with_reranker.csv` and `.../no_reranker.csv`

**Metrics**

* **Precision@1** – did the answer include any `gold_contains` substring
* **Attribution Accuracy** – did the first cited source match `gold_doc_titles`
* **Contradiction Rate** – share of answers with `contrad_prob > 0.5`
* **P95_Latency_ms** – 95th percentile API latency (client-side measured)
* **Avg_Cost_USD** – (uses `PRICE_IN/OUT_PER_1K` × Groq usage tokens if returned)

> Improve confidence: expand dataset (100+ Qs), add hard negatives, adversarial questions, conflict cases; report p50/p95/p99 latency and confidence intervals.

---

## 🖥️ Side-by-Side Demo (Reranker vs No Reranker)

Run:

```bash
uv run streamlit run ui/demo_compare.py
```

![alt text](image-1.png)

![alt text](image-2.png)

What you’ll see:

* Left: **with reranker**; Right: **without**
* Inline citations in the answer (`[S#]`)
* A **snippet viewer** showing the most relevant sentences per cited source
* Contradiction probability

---

## 🔧 Tuning & Tips

* **Speed**

  * Reduce `top_k` for reranker (e.g., 6 → 4)
  * Use `BAAI/bge-reranker-v2-m3` (faster)
  * Cache embeddings & reranker logits
* **Quality**

  * Adjust `CHUNK_SIZE`, `CHUNK_OVERLAP` in `app/config.py`
  * Try different fusion settings: `FUSION_K`, `RRF_K`
  * Swap embeddings (e.g., `e5-small-v2`) or multilingual models
* **Guardrail**

  * Tune NLI threshold (default comparison in eval uses 0.5)
  * For conflicts, expect multiple `[S#]` with cautious language

---

## 🪪 Security & Data

* Keep secrets in `.env` (never commit real keys)
* Local indexes under `data/index` (can be encrypted at rest if needed)
* For sensitive deployments, run offline LLMs (Ollama/GGUF) and local rerankers/NLI

---

## 🧰 Troubleshooting

* **500 on `/ask`**: check `http://127.0.0.1:8000/debug/ping` (models loaded?), verify `.env` keys, ensure first-run internet for HF downloads.
* **Windows HF cache**: run once with admin rights or set a writable `HF_HOME`.
* **No cost shown**: set `PRICE_IN_PER_1K` / `PRICE_OUT_PER_1K` and ensure Groq `usage` is surfaced.

---

## 🗺️ Roadmap

* HTML eval report with charts (Pandas/Plotly)
* Retrieval metrics (Recall@k, MRR, NDCG) pre/post rerank
* Dockerfile + Compose (API, UI, observability)
* Multi-tenant auth & quotas (ABAC, per-tenant namespaces)

---

## 📄 License

MIT (adjust as you prefer)

---


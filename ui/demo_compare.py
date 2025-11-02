import requests, re
import streamlit as st

st.set_page_config(page_title="Policy Copilot — Compare", page_icon="🆚", layout="wide")
API = st.secrets.get("API_URL", "http://127.0.0.1:8000")

st.title("🆚 With vs Without Reranker")

q = st.text_input("Question", "When must conflicts of interest be reported?")
go = st.button("Run comparison", type="primary")

def run(query, use_reranker: bool):
    r = requests.post(f"{API}/ask", json={"query": query, "use_reranker": use_reranker}, timeout=120)
    r.raise_for_status()
    return r.json()

def highlight(text: str, phrases):
    """Very simple highlighter for key phrases (or just show full chunk)."""
    if not phrases: return text
    out = text
    for p in phrases:
        if not p.strip(): continue
        out = re.sub(re.escape(p), f"<mark>{p}</mark>", out, flags=re.IGNORECASE)
    return out

if go and q.strip():
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("With reranker ✅")
        with st.spinner("Running..."):
            a1 = run(q, True)
        st.write(a1["answer"])
        st.caption(f"Contradiction prob: {a1['contrad_prob']:.2f}")
        st.markdown("**Sources**")
        # highlight: take short n-grams from the answer sentences near [S#] markers if you want;
        # simplest version: show each cited chunk and let the user scan it.
        for c in a1["citations"]:
            with st.expander(f"{c['id']} — {c['meta'].get('title')}"):
                st.code(c["text"])

    with c2:
        st.subheader("Without reranker ❌")
        with st.spinner("Running..."):
            a2 = run(q, False)
        st.write(a2["answer"])
        st.caption(f"Contradiction prob: {a2['contrad_prob']:.2f}")
        st.markdown("**Sources**")
        for c in a2["citations"]:
            with st.expander(f"{c['id']} — {c['meta'].get('title')}"):
                st.code(c["text"])

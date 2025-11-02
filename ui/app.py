import requests
import streamlit as st

st.set_page_config(page_title="Policy Copilot", page_icon="📑", layout="wide")
API = st.secrets.get("API_URL", "http://127.0.0.1:8000")

st.title("📑 Policy Copilot — Trustworthy Citations")

col1, col2 = st.columns([2,1])

with col1:
    q = st.text_input("Ask a policy question", placeholder="When are conflicts of interest due, and how to report?")
    run = st.button("Ask", type="primary")
    placeholder = st.empty()

with col2:
    if st.button("Reindex docs"):
        r = requests.post(f"{API}/ingest", timeout=120)
        st.success(r.json())

if run and q.strip():
    with st.spinner("Retrieving, reranking, verifying..."):
        r = requests.post(f"{API}/ask", json={"query": q}, timeout=180).json()
    st.markdown("### Answer")
    st.write(r["answer"])
    st.caption(f"Contradiction probability: {r['contrad_prob']:.2f}")

    st.markdown("### Sources")
    for c in r["citations"]:
        with st.expander(f"{c['id']} — {c['meta'].get('title')} (score {c['score']:.3f})"):
            st.code(c["text"])

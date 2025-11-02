from groq import Groq
from .config import settings

client = Groq(api_key=settings.GROQ_API_KEY)

SYSTEM = """You are Policy Copilot. Answer ONLY from the provided sources.
- Use concise, precise language.
- Include inline citation markers like [S1], [S2] at the end of sentences they support.
- If unsure or not covered, say "Not found in policy." and explain briefly.
- Do NOT invent facts. Do not cite sources that are not provided.
"""

def answer_with_citations(query: str, sources: list[dict]) -> str:
    context_lines = []
    for i, s in enumerate(sources, start=1):
        head = f"[S{i}] {s['meta'].get('title','doc')} (chunk {s['meta'].get('chunk_id')})"
        context_lines.append(head + "\n" + s["text"])
    context = "\n\n".join(context_lines)

    user = f"""Question: {query}

You must answer using ONLY these sources:

{context}

Instruction:
- Cite as [S1], [S2], ... matching the numbering above.
- Prefer quoting exact sentences (short).
- If multiple sources conflict, call it out and explain carefully with citations.
"""

    resp = client.chat.completions.create(
        model=settings.LLM_MODEL,
        temperature=0.2,
        messages=[{"role":"system","content":SYSTEM},{"role":"user","content":user}],
    )
    msg = resp.choices[0].message.content.strip()
    usage = getattr(resp, "usage", None)
    usage = usage.model_dump() if usage else {}
    return msg, usage

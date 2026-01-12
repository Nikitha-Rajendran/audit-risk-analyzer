from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List
import json

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from .config import Settings
from .utils_text import safe_json_extract
from .prompt_variants import PROMPTS

def load_vectorstore(artifacts_dir: str) -> FAISS:
    settings = Settings()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=settings.openai_api_key)
    return FAISS.load_local(str(Path(artifacts_dir) / "faiss_index"), embeddings, allow_dangerous_deserialization=True)

def get_context(query: str, vs: FAISS, k: int) -> str:
    docs = vs.similarity_search(query, k=k)
    parts = []
    for d in docs:
        md = d.metadata
        parts.append(f"[doc_id={md.get('doc_id')} process={md.get('process')} risk_level={md.get('risk_level')}]\n" + d.page_content)
    return "\n\n---\n\n".join(parts)

def run_eval(query: str, artifacts_dir: str = "artifacts", k: int = 5) -> Dict[str, Any]:
    settings = Settings()
    if not settings.openai_api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Set it in .env.")

    vs = load_vectorstore(artifacts_dir)
    context = get_context(query, vs, k)

    llm = ChatOpenAI(api_key=settings.openai_api_key, model=settings.model, temperature=settings.temperature)

    results = {}
    for name, p in PROMPTS.items():
        msg = llm.invoke([
            {"role": "system", "content": p["system"]},
            {"role": "user", "content": p["user_template"].format(context=context)}
        ])
        raw = msg.content if hasattr(msg, "content") else str(msg)
        extracted = safe_json_extract(raw)
        try:
            parsed = json.loads(extracted)
        except Exception:
            parsed = {"error": "json_parse_failed", "raw": raw}
        results[name] = parsed

    return {"query": query, "k": k, "results": results}

if __name__ == "__main__":
    out = run_eval("Find evidence of revenue cutoff risks and manual journal entries near period end.", k=6)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/prompt_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote reports/prompt_eval.json")

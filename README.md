# Project 1 — LLM-Powered Audit Risk Analyzer (OpenAI + LangChain)

This project builds an end-to-end **GenAI risk screening tool** for Audit & Assurance:
- Ingest audit-style documents
- Build a vector index (FAISS + embeddings)
- Retrieve relevant excerpts (RAG)
- Use prompt-engineered LLM calls to produce **structured, evidence-backed** risk outputs

## Why this is relevant to Deloitte
Audit teams review long narratives (controls, observations, notes). This tool:
- Summarizes key facts
- Flags risk indicators and control gaps
- Produces structured JSON outputs that can plug into workflows

## What’s included
- Synthetic audit documents (`data/audit_docs.csv` and `data/docs/*.txt`) — **no external downloads**
- RAG pipeline (FAISS vector store)
- 3 prompt variants + evaluation script
- Strict, evidence-based JSON outputs (no guessing)

## Repo structure
```
project1_llm_audit_risk_analyzer/
  data/
  src/
  reports/
  artifacts/               # created after indexing
  .env.example
  requirements.txt
```

## Setup
1) Create a virtual environment (recommended)
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2) Add your OpenAI key
```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY=...
```

## Run: Build the vector index
```bash
python -m src.build_index
```
This creates `artifacts/faiss_index` and `artifacts/index_stats.json`.

## Run: Analyze a query (RAG)
```bash
python -m src.risk_analyzer
```
Edit the query inside `src/risk_analyzer.py` or call `analyze_query()` from your own script.

## Run: Compare prompt variants
```bash
python -m src.evaluate_prompts
```
Outputs: `reports/prompt_eval.json`

## Suggested resume bullet
> Built an LLM-powered audit risk analysis system using OpenAI and LangChain to summarize financial documents, extract key risk indicators, and identify potential control weaknesses through prompt-engineered, evidence-backed RAG workflows.

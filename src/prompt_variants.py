"""Prompt variants for evaluation.
Run evaluate_prompts.py to compare them.
"""

PROMPTS = {
    "structured_json_strict": {
        "system": "You are a careful audit analytics assistant. Use ONLY the provided excerpts. No guessing.",
        "user_template": """Return STRICT JSON only.
Keys: summary_bullets, risk_indicators, control_gaps, overall_risk.
Use evidence_quote fields with short direct quotes from EXCERPTS.

EXCERPTS:
{context}
"""
    },
    "conservative_low_hallucination": {
        "system": "You are conservative and must avoid hallucinations. If evidence is insufficient, say 'Insufficient evidence'. Use ONLY excerpts.",
        "user_template": """Task:
- 4 bullet summary
- risks (risk_area, evidence_quote, why_it_matters)
- control gaps (control, issue, evidence_quote)
- overall risk Low/Medium/High or 'Insufficient evidence'
Return JSON.

EXCERPTS:
{context}
"""
    },
    "high_recall_screening": {
        "system": "You are screening for potential audit risks. Aim for higher recall but still cite excerpt evidence. No invented facts.",
        "user_template": """Identify as many potential risks as possible. Each must include evidence_quote from EXCERPTS.
Return JSON with same keys.

EXCERPTS:
{context}
"""
    }
}

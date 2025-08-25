"""
Flask CV↔Job Matcher using Mistral AI
-------------------------------------------------
Single-file Flask app that lets a user upload a CV (PDF/DOCX) and paste a job description.
It calls the Mistral AI Chat Completions API to:
  • Compute a matching percentage
  • Provide recommendations for the candidate
  • Provide recommendations for the recruiter

Features
- Works with PDF and DOCX, plus plain text fallback
- No disk writes (processes files in-memory)
- JSON API + simple UI (single HTML template via render_template_string)
- Graceful fallback scoring if LLM call fails

QUICK START
===========
1) Python 3.10+
2) pip install -r requirements below (you can copy them into a requirements.txt):

Flask==3.0.3
python-docx==1.1.2
PyPDF2==3.0.1
requests==2.32.3
python-dotenv==1.0.1

3) Export your Mistral API key (Linux/macOS):
   export MISTRAL_API_KEY="sk-..."
   # or Windows (PowerShell):
   setx MISTRAL_API_KEY "sk-..."

4) Run:
   python app.py

5) Open http://127.0.0.1:5000 in your browser.

NOTE: You can switch models via MISTRAL_MODEL env var (default: mistral-large-latest)

Security Notes
- This demo processes CV text in memory and does NOT store files on disk.
- You should add rate limiting, auth, and HTTPS for production.
"""

from __future__ import annotations
import json
import os
import re
from io import BytesIO
from typing import Any, Dict, Tuple

import requests
from flask import Flask, jsonify, render_template_string, request
from PyPDF2 import PdfReader
from docx import Document
from dotenv import load_dotenv

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "yQW0P4FgrxIM30iFYh89RmKdoXxn8TgP")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
MISTRAL_ENDPOINT = os.getenv("MISTRAL_ENDPOINT", "https://api.mistral.ai/v1/chat/completions")

app = Flask(__name__)

# ---------- Utilities ----------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        bio = BytesIO(file_bytes)
        reader = PdfReader(bio)
        texts = []
        for page in reader.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n".join(t.strip() for t in texts if t)
    except Exception as e:
        return f"[PDF parse error] {e}".strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    try:
        bio = BytesIO(file_bytes)
        doc = Document(bio)
        parts = []
        for p in doc.paragraphs:
            txt = (p.text or "").strip()
            if txt:
                parts.append(txt)
        # Tables too
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join((cell.text or "").strip() for cell in row.cells))
        return "\n".join(parts)
    except Exception as e:
        return f"[DOCX parse error] {e}".strip()


def extract_cv_text(file_storage) -> Tuple[str, str]:
    """Return (text, detail) — text extracted + the format detected."""
    if not file_storage:
        return "", "none"
    fname = (file_storage.filename or "").lower()
    data = file_storage.read()
    file_storage.stream.seek(0)
    if fname.endswith(".pdf"):
        return extract_text_from_pdf(data), "pdf"
    if fname.endswith(".docx"):
        return extract_text_from_docx(data), "docx"
    # Fallback: treat as text
    try:
        return data.decode("utf-8", errors="ignore"), "txt"
    except Exception:
        return "", "unknown"


def build_prompt(cv_text: str, job_text: str) -> Dict[str, Any]:
    system = (
        "You are an expert HR tech assistant and recruiting analyst. "
        "Given a candidate CV and a job description, you must output STRICT JSON only. "
        "Evaluate skill overlap, seniority fit, domain match, toolchain familiarity, and red flags. "
        "Score from 0 to 100 for match_percent. Provide concrete, actionable recommendations."
    )
    user = (
        "Return JSON with this schema:**\n"
        "{\n"
        "  \"match_percent\": <integer 0-100>,\n"
        "  \"candidate_recommendations\": [\"...\"],\n"
        "  \"recruiter_recommendations\": [\"...\"],\n"
        "  \"top_matched_skills\": [\"...\"],\n"
        "  \"missing_but_important\": [\"...\"],\n"
        "  \"rationale\": \"1-3 sentence summary\"\n"
        "}\n\n"
        f"CV_TEXT:\n{cv_text[:40000]}\n\n"
        f"JOB_DESCRIPTION:\n{job_text[:20000]}\n"
    )
    return {
        "model": MISTRAL_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},  # Ask for JSON, but still parse defensively
    }


def call_mistral(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not MISTRAL_API_KEY:
        raise RuntimeError("MISTRAL_API_KEY is not set")
    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json",
    }
    resp = requests.post(MISTRAL_ENDPOINT, headers=headers, data=json.dumps(payload), timeout=60)
    resp.raise_for_status()
    data = resp.json()
    # Expected: { choices: [ { message: { content: "{...json...}" } } ] }
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    if isinstance(content, dict):
        return content
    # Extract JSON object from text content
    m = re.search(r"\{[\s\S]*\}$", content.strip())
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    # Last resort
    try:
        return json.loads(content)
    except Exception:
        return {
            "match_percent": None,
            "candidate_recommendations": [],
            "recruiter_recommendations": [],
            "top_matched_skills": [],
            "missing_but_important": [],
            "rationale": "Model returned non-JSON; unable to parse.",
        }


def heuristic_score(cv_text: str, job_text: str) -> int:
    """A tiny fallback cosine-ish score using token overlap (very rough)."""
    cv_tokens = set(re.findall(r"[a-zA-Z0-9+#.\-]{2,}", cv_text.lower()))
    job_tokens = set(re.findall(r"[a-zA-Z0-9+#.\-]{2,}", job_text.lower()))
    if not cv_tokens or not job_tokens:
        return 0
    overlap = len(cv_tokens & job_tokens)
    base = len(job_tokens)
    pct = int(round(100 * min(1.0, overlap / max(10, base))))
    return pct


# ---------- Routes ----------

@app.get("/")
def index():
    return render_template_string(INDEX_HTML, mistral_model=MISTRAL_MODEL, api_on=bool(MISTRAL_API_KEY))


@app.post("/analyze")
def analyze():
    try:
        cv_file = request.files.get("cv")
        job_text = (request.form.get("job_text") or "").strip()
        if not cv_file and not job_text:
            return jsonify({"error": "Please provide a CV file and a job description."}), 400

        cv_text, fmt = extract_cv_text(cv_file) if cv_file else ("", "none")
        if not cv_text and fmt != "none":
            return jsonify({"error": f"Could not read CV content (format={fmt})."}), 400
        if not job_text:
            return jsonify({"error": "Job description is required."}), 400

        result: Dict[str, Any] = {}
        if MISTRAL_API_KEY:
            payload = build_prompt(cv_text, job_text)
            try:
                result = call_mistral(payload)
            except Exception as e:
                # Fallback if LLM fails
                result = {
                    "match_percent": heuristic_score(cv_text, job_text),
                    "candidate_recommendations": [
                        "Add more role-specific keywords from the job description.",
                        "Quantify achievements (metrics, impact, scale).",
                    ],
                    "recruiter_recommendations": [
                        "Clarify must-have vs. nice-to-have skills.",
                        "Include tool/version specifics to improve match signal.",
                    ],
                    "top_matched_skills": [],
                    "missing_but_important": [],
                    "rationale": f"LLM call failed: {e}",
                }
        else:
            # No API key configured: heuristic only
            result = {
                "match_percent": heuristic_score(cv_text, job_text),
                "candidate_recommendations": [
                    "Provide a richer skills section mirroring job keywords.",
                    "Show measurable outcomes and project links.",
                ],
                "recruiter_recommendations": [
                    "Add salary range and seniority signals to the JD.",
                    "List 5-7 core responsibilities and 5-7 key requirements.",
                ],
                "top_matched_skills": [],
                "missing_but_important": [],
                "rationale": "Heuristic-only mode (no MISTRAL_API_KEY).",
            }

        # Normalize fields
        result.setdefault("match_percent", None)
        result.setdefault("candidate_recommendations", [])
        result.setdefault("recruiter_recommendations", [])
        result.setdefault("top_matched_skills", [])
        result.setdefault("missing_but_important", [])
        result.setdefault("rationale", "")

        return jsonify({
            "ok": True,
            "format": fmt,
            "result": result,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------- Template ----------

INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CV ↔ Job Matcher (Mistral)</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
  <style>
    :root { --bg:#0b1220; --card:#111a2b; --muted:#7d8aa6; --text:#e6eefc; --accent:#4da3ff; --ok:#2ecc71; --warn:#f39c12; --err:#e74c3c; }
    *{box-sizing:border-box} body{margin:0;font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;background:linear-gradient(180deg,#0b1220,#0a0f1a);color:var(--text)}
    .container{max-width:1100px;margin:24px auto;padding:0 16px}
    .header{display:flex;align-items:center;justify-content:space-between;margin-bottom:16px}
    .title{font-weight:700;font-size:20px;letter-spacing:.3px}
    .badge{font-size:12px;padding:4px 8px;border-radius:999px;background:rgba(77,163,255,.12);color:var(--accent);border:1px solid rgba(77,163,255,.25)}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
    .card{background:var(--card);border:1px solid rgba(255,255,255,.06);border-radius:14px;padding:14px}
    label{display:block;font-size:12px;color:var(--muted);margin-bottom:8px}
    textarea{width:100%;min-height:320px;background:#0c1424;color:var(--text);border:1px solid rgba(255,255,255,.06);border-radius:10px;padding:10px;resize:vertical}
    input[type=file]{width:100%;padding:10px;background:#0c1424;color:var(--muted);border:1px dashed rgba(255,255,255,.2);border-radius:10px}
    .actions{display:flex;gap:10px;align-items:center;margin-top:10px}
    button{background:var(--accent);color:#061224;border:none;border-radius:10px;padding:10px 14px;font-weight:600;cursor:pointer}
    button:disabled{opacity:.6;cursor:not-allowed}
    .muted{color:var(--muted);font-size:12px}
    .result{margin-top:16px}
    .pill{display:inline-block;padding:4px 8px;border-radius:999px;font-size:12px;margin-right:6px;border:1px solid rgba(255,255,255,.08);background:#0e1830}
    .list{margin:8px 0 0 18px}
    .list li{margin-bottom:6px}
    .err{color:var(--err)}
    .ok{color:var(--ok)}
    .footer{margin-top:24px;color:var(--muted);font-size:12px;display:flex;justify-content:space-between}
    .tiny{font-size:11px}
    .mono{font-family: ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,"Liberation Mono","Courier New",monospace;}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="title">CV ↔ Job Matcher</div>
      <div class="badge">Model: {{ mistral_model }} {% if not api_on %} (API key missing — heuristic mode){% endif %}</div>
    </div>

    <form id="match-form">
      <div class="grid">
        <div class="card">
          <label>Upload Candidate CV (PDF or DOCX)</label>
          <input id="cv" name="cv" type="file" accept=".pdf,.docx,.txt" />
          <div class="muted tiny" style="margin-top:6px">Files processed in-memory. Not stored on server.</div>
        </div>
        <div class="card">
          <label>Paste Job Description</label>
          <textarea id="job_text" name="job_text" placeholder="Paste the role, responsibilities, must-haves, and nice-to-haves..."></textarea>
        </div>
      </div>
      <div class="actions">
        <button id="analyze" type="submit">Analyze Match</button>
        <span id="status" class="muted">Idle</span>
      </div>
    </form>

    <div id="result" class="result"></div>

    <div class="footer">
      <div>⚠️ Demo only — add authentication, logging, and HTTPS for production.</div>
      <div class="tiny">Powered by Mistral API client</div>
    </div>
  </div>

<script>
const form = document.getElementById('match-form');
const resultDiv = document.getElementById('result');
const statusEl = document.getElementById('status');
const btn = document.getElementById('analyze');

function esc(str){
  return (str||"").replace(/[&<>]/g, s => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[s]));
}

form.addEventListener('submit', async (e)=>{
  e.preventDefault();
  resultDiv.innerHTML = '';
  btn.disabled = true; statusEl.textContent = 'Analyzing…';

  const fd = new FormData(form);

  try{
    const res = await fetch('/analyze', { method: 'POST', body: fd });
    const data = await res.json();
    if(!res.ok){ throw new Error(data.error || 'Request failed'); }

    const r = data.result || {};
    const pct = (r.match_percent===null || r.match_percent===undefined) ? '—' : r.match_percent + '%';

    resultDiv.innerHTML = `
      <div class="card">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <div class="pill">Format: ${esc(data.format)}</div>
          <div class="pill">Match: <span class="mono" style="font-weight:700">${esc(pct)}</span></div>
        </div>
        <div style="margin-top:10px">
          <div class="muted" style="margin-bottom:6px">Summary</div>
          <div>${esc(r.rationale)}</div>
        </div>
      </div>

      <div class="grid" style="margin-top:12px">
        <div class="card">
          <div style="font-weight:700;margin-bottom:8px">Top Matched Skills</div>
          <ul class="list">${(r.top_matched_skills||[]).map(x=>`<li>${esc(x)}</li>`).join('') || '<li class="muted">—</li>'}</ul>
        </div>
        <div class="card">
          <div style="font-weight:700;margin-bottom:8px">Missing but Important</div>
          <ul class="list">${(r.missing_but_important||[]).map(x=>`<li>${esc(x)}</li>`).join('') || '<li class="muted">—</li>'}</ul>
        </div>
      </div>

      <div class="grid" style="margin-top:12px">
        <div class="card">
          <div style="font-weight:700;margin-bottom:8px">Recommendations for Candidate</div>
          <ul class="list">${(r.candidate_recommendations||[]).map(x=>`<li>${esc(x)}</li>`).join('') || '<li class="muted">—</li>'}</ul>
        </div>
        <div class="card">
          <div style="font-weight:700;margin-bottom:8px">Recommendations for Recruiter</div>
          <ul class="list">${(r.recruiter_recommendations||[]).map(x=>`<li>${esc(x)}</li>`).join('') || '<li class="muted">—</li>'}</ul>
        </div>
      </div>
    `;
    statusEl.textContent = 'Done';
  }catch(err){
    statusEl.textContent = 'Error';
    resultDiv.innerHTML = `<div class="card"><div class="err">${esc(err.message||String(err))}</div></div>`;
  }finally{
    btn.disabled = false;
  }
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(debug=True)  # For production, set debug=False and use a WSGI server

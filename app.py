"""
SMS Spam Classifier — FastAPI app with built-in UI dashboard
Bonus: /predict endpoint (+5 marks)
Run:  uvicorn app:app --reload
"""

import os
import json
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import features  # noqa: F401 — registers custom classes for joblib unpickling
from predict import predict, load_model

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.joblib")

app = FastAPI(
    title="SMS Spam Classifier API",
    description="NLP binary classifier — spam vs ham",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
_pipeline = None

@app.on_event("startup")
def startup_event():
    global _pipeline
    try:
        _pipeline = load_model()
    except FileNotFoundError:
        pass   # /predict will return 503 until model is trained


# ─── Schemas ──────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    message: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"message": "Free entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005."}
            ]
        }
    }

class PredictResponse(BaseModel):
    label:     str
    spam_prob: float
    ham_prob:  float
    message:   str


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard():
    return HTMLResponse(content=DASHBOARD_HTML)


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict_endpoint(req: PredictRequest):
    """Classify a single SMS message as spam or ham."""
    if _pipeline is None:
        raise HTTPException(status_code=503,
                            detail="Model not loaded. Run  python train.py  first.")
    result = predict(req.message, _pipeline)
    if result["error"]:
        raise HTTPException(status_code=422, detail=result["error"])
    return PredictResponse(
        label=result["label"],
        spam_prob=result["spam_prob"],
        ham_prob=result["ham_prob"],
        message=req.message,
    )


@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "model_loaded": _pipeline is not None}


@app.get("/examples", tags=["System"])
def examples():
    return {
        "spam_examples": [
            "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward!",
            "Free entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005.",
            "Congratulations! You've been selected for a cash prize. Call now to claim.",
        ],
        "ham_examples": [
            "Hey, are you free this evening for dinner?",
            "I'll be home by 7. Can you pick up some milk on the way?",
            "The meeting has been moved to 3pm tomorrow.",
        ],
    }


# ─── Dashboard HTML ───────────────────────────────────────────────────────────

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>SMS Spam Classifier</title>
<style>
  :root {
    --bg: #0f172a; --surface: #1e293b; --surface2: #263148;
    --accent: #38bdf8; --spam: #f43f5e; --ham: #22c55e;
    --text: #e2e8f0; --muted: #94a3b8; --border: #334155;
    --radius: 12px; --font: 'Segoe UI', system-ui, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: var(--font);
         min-height: 100vh; display: flex; flex-direction: column; align-items: center;
         padding: 2rem 1rem; }

  /* Header */
  header { text-align: center; margin-bottom: 2.5rem; }
  header h1 { font-size: 2.2rem; font-weight: 700; letter-spacing: -0.5px;
               background: linear-gradient(135deg, var(--accent), #818cf8);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  header p  { color: var(--muted); margin-top: 0.4rem; font-size: 0.95rem; }
  .badge { display: inline-block; background: var(--surface2); border: 1px solid var(--border);
           border-radius: 999px; padding: 2px 10px; font-size: 0.75rem; color: var(--accent);
           margin-top: 0.6rem; }

  /* Layout */
  .main-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem;
               max-width: 1000px; width: 100%; }
  @media (max-width: 700px) { .main-grid { grid-template-columns: 1fr; } }

  /* Cards */
  .card { background: var(--surface); border: 1px solid var(--border);
          border-radius: var(--radius); padding: 1.5rem; }
  .card h2 { font-size: 1rem; font-weight: 600; color: var(--accent);
             margin-bottom: 1rem; display: flex; align-items: center; gap: 0.5rem; }

  /* Classifier card — full width */
  .full-width { grid-column: 1 / -1; }

  /* Textarea + button */
  textarea { width: 100%; height: 110px; background: var(--bg); border: 1px solid var(--border);
             border-radius: 8px; color: var(--text); font-family: var(--font); font-size: 0.95rem;
             padding: 0.75rem; resize: vertical; outline: none; transition: border-color .2s; }
  textarea:focus { border-color: var(--accent); }
  .btn-row { display: flex; gap: 0.75rem; margin-top: 0.75rem; flex-wrap: wrap; }
  button { cursor: pointer; border: none; border-radius: 8px; padding: 0.55rem 1.2rem;
           font-weight: 600; font-size: 0.9rem; transition: opacity .2s, transform .1s; }
  button:active { transform: scale(0.97); }
  .btn-primary { background: var(--accent); color: #0f172a; }
  .btn-secondary { background: var(--surface2); color: var(--muted); border: 1px solid var(--border); }
  .btn-spam { background: #fda4af; color: #881337; }
  .btn-ham  { background: #bbf7d0; color: #14532d; }
  button:disabled { opacity: 0.4; cursor: not-allowed; }

  /* Result box */
  #result { margin-top: 1.2rem; border-radius: 8px; padding: 1.1rem 1.3rem;
            display: none; border: 2px solid transparent; }
  #result.spam { background: rgba(244,63,94,.1); border-color: var(--spam); }
  #result.ham  { background: rgba(34,197,94,.1);  border-color: var(--ham);  }
  .result-label { font-size: 1.5rem; font-weight: 800; letter-spacing: 1px; }
  .result-label.spam { color: var(--spam); }
  .result-label.ham  { color: var(--ham);  }
  .prob-row { display: flex; align-items: center; gap: 0.6rem; margin-top: 0.6rem;
              font-size: 0.85rem; color: var(--muted); }
  .prob-bar-wrap { flex: 1; height: 8px; background: var(--border); border-radius: 999px; overflow: hidden; }
  .prob-bar { height: 100%; border-radius: 999px; transition: width .4s ease; }
  .prob-bar.spam { background: var(--spam); }
  .prob-bar.ham  { background: var(--ham);  }
  .prob-val { width: 48px; text-align: right; font-weight: 600; color: var(--text); }

  /* History */
  #history-list { list-style: none; display: flex; flex-direction: column; gap: 0.5rem;
                  max-height: 320px; overflow-y: auto; }
  #history-list:empty::after { content: "No predictions yet."; color: var(--muted);
                                font-size: 0.85rem; }
  .hist-item { background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
               padding: 0.6rem 0.9rem; font-size: 0.82rem; cursor: pointer;
               transition: border-color .15s; }
  .hist-item:hover { border-color: var(--accent); }
  .hist-item .hi-label { font-weight: 700; margin-right: 0.4rem; }
  .hist-item .hi-label.spam { color: var(--spam); }
  .hist-item .hi-label.ham  { color: var(--ham);  }
  .hist-item .hi-text { color: var(--muted); white-space: nowrap; overflow: hidden;
                        text-overflow: ellipsis; max-width: 200px; display: inline-block;
                        vertical-align: middle; }

  /* Examples */
  .ex-btn { margin: 0.25rem 0.25rem 0 0; font-size: 0.78rem; padding: 0.3rem 0.7rem; }

  /* Stats */
  .stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; }
  .stat-box  { background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
               padding: 0.8rem; text-align: center; }
  .stat-val  { font-size: 1.5rem; font-weight: 800; }
  .stat-lbl  { font-size: 0.75rem; color: var(--muted); margin-top: 0.1rem; }
  .stat-spam { color: var(--spam); }
  .stat-ham  { color: var(--ham);  }
  .stat-total{ color: var(--accent); }

  /* Loading spinner */
  .spinner { display: inline-block; width: 16px; height: 16px; border: 2px solid var(--border);
             border-top-color: var(--accent); border-radius: 50%; animation: spin .6s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Status dot */
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .dot.green  { background: var(--ham); }
  .dot.red    { background: var(--spam); }
  #api-status { font-size: 0.8rem; color: var(--muted); display: flex; align-items: center;
                gap: 0.4rem; margin-top: 0.75rem; }

  footer { margin-top: 3rem; color: var(--muted); font-size: 0.8rem; text-align: center; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
</style>
</head>
<body>

<header>
  <h1>📱 SMS Spam Classifier</h1>
  <p>NLP-powered binary text classification &mdash; spam or ham?</p>
  <span class="badge">TF-IDF + Logistic Regression · UCI SMS Spam Collection</span>
</header>

<div class="main-grid">

  <!-- ── Classifier ── -->
  <div class="card full-width">
    <h2>🔍 Classify a Message</h2>
    <textarea id="sms-input" placeholder="Paste or type an SMS message here…"></textarea>
    <div class="btn-row">
      <button class="btn-primary" onclick="classify()" id="classify-btn">Classify</button>
      <button class="btn-secondary" onclick="clearAll()">Clear</button>
      <button class="btn-spam ex-btn" onclick="loadExample('spam')">Load spam example</button>
      <button class="btn-ham ex-btn"  onclick="loadExample('ham')">Load ham example</button>
    </div>

    <div id="result">
      <div style="display:flex;align-items:center;gap:1rem;flex-wrap:wrap">
        <span class="result-label" id="res-label"></span>
        <span id="res-icon" style="font-size:1.8rem"></span>
      </div>
      <div class="prob-row" style="margin-top:0.9rem">
        <span style="width:40px">Spam</span>
        <div class="prob-bar-wrap"><div class="prob-bar spam" id="bar-spam" style="width:0%"></div></div>
        <span class="prob-val" id="val-spam"></span>
      </div>
      <div class="prob-row">
        <span style="width:40px">Ham</span>
        <div class="prob-bar-wrap"><div class="prob-bar ham" id="bar-ham" style="width:0%"></div></div>
        <span class="prob-val" id="val-ham"></span>
      </div>
    </div>
    <div id="api-status">
      <span class="dot" id="status-dot"></span>
      <span id="status-text">Checking API…</span>
    </div>
  </div>

  <!-- ── Session Stats ── -->
  <div class="card">
    <h2>📊 Session Statistics</h2>
    <div class="stat-grid">
      <div class="stat-box"><div class="stat-val stat-total" id="stat-total">0</div>
           <div class="stat-lbl">Total classified</div></div>
      <div class="stat-box"><div class="stat-val stat-spam" id="stat-spam">0</div>
           <div class="stat-lbl">Spam detected</div></div>
      <div class="stat-box"><div class="stat-val stat-ham" id="stat-ham">0</div>
           <div class="stat-lbl">Ham passed</div></div>
      <div class="stat-box"><div class="stat-val" id="stat-rate" style="color:#f59e0b">—</div>
           <div class="stat-lbl">Spam rate</div></div>
    </div>
  </div>

  <!-- ── History ── -->
  <div class="card">
    <h2>📋 History
      <button class="btn-secondary" style="margin-left:auto;padding:3px 10px;font-size:0.75rem"
              onclick="clearHistory()">Clear</button>
    </h2>
    <ul id="history-list"></ul>
  </div>


</div>

<footer>
  SMS Spam Classifier · UCI SMS Spam Collection ·
  <a href="/docs" target="_blank">API docs</a>
</footer>

<script>
  const EXAMPLES = {
    spam: [
      "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
      "Free entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's",
      "Congratulations ur awarded 500 of bonus points. call customer service 09061743806 Pobox 4403Ldnw1a7rw18",
    ],
    ham: [
      "Hey, are you coming to the party tonight? Let me know if you need a lift.",
      "I'll be home by 7. Can you pick up some milk and bread on the way back?",
      "The meeting has been rescheduled to 3pm on Thursday. See you there!",
    ],
  };

  let stats = { total: 0, spam: 0, ham: 0 };
  let history = [];

  async function classify() {
    const text = document.getElementById("sms-input").value.trim();
    if (!text) { alert("Please enter a message."); return; }
    const btn = document.getElementById("classify-btn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Classifying…';

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });
      if (!res.ok) {
        const err = await res.json();
        alert("Error: " + (err.detail || res.statusText));
        return;
      }
      const data = await res.json();
      showResult(data);
      updateStats(data.label);
      addHistory(data, text);
    } catch (e) {
      alert("Network error: " + e.message);
    } finally {
      btn.disabled = false;
      btn.innerHTML = "Classify";
    }
  }

  function showResult(data) {
    const box = document.getElementById("result");
    box.className = "";
    box.style.display = "block";
    void box.offsetWidth;   // reflow for animation
    box.classList.add(data.label);

    document.getElementById("res-label").textContent = data.label.toUpperCase();
    document.getElementById("res-label").className = "result-label " + data.label;
    document.getElementById("res-icon").textContent = data.label === "spam" ? "🚫" : "✅";

    const sp = (data.spam_prob * 100).toFixed(1);
    const hp = (data.ham_prob  * 100).toFixed(1);
    document.getElementById("bar-spam").style.width = sp + "%";
    document.getElementById("bar-ham").style.width  = hp + "%";
    document.getElementById("val-spam").textContent = sp + "%";
    document.getElementById("val-ham").textContent  = hp + "%";
  }

  function updateStats(label) {
    stats.total++;
    stats[label]++;
    document.getElementById("stat-total").textContent = stats.total;
    document.getElementById("stat-spam").textContent  = stats.spam;
    document.getElementById("stat-ham").textContent   = stats.ham;
    const rate = stats.total > 0 ? ((stats.spam / stats.total) * 100).toFixed(0) + "%" : "—";
    document.getElementById("stat-rate").textContent = rate;
  }

  function addHistory(data, text) {
    history.unshift({ label: data.label, text, spam_prob: data.spam_prob });
    const ul = document.getElementById("history-list");
    const li = document.createElement("li");
    li.className = "hist-item";
    li.onclick = () => { document.getElementById("sms-input").value = text; classify(); };
    li.innerHTML = `<span class="hi-label ${data.label}">${data.label.toUpperCase()}</span>
      <span class="hi-text">${escHtml(text)}</span>
      <span style="float:right;color:var(--muted);font-size:0.78rem">${(data.spam_prob*100).toFixed(0)}%</span>`;
    ul.prepend(li);
  }

  function clearAll() {
    document.getElementById("sms-input").value = "";
    document.getElementById("result").style.display = "none";
  }

  function clearHistory() {
    history = [];
    document.getElementById("history-list").innerHTML = "";
  }

  function loadExample(type) {
    const arr = EXAMPLES[type];
    const txt = arr[Math.floor(Math.random() * arr.length)];
    document.getElementById("sms-input").value = txt;
    classify();
  }

  function escHtml(s) {
    return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  }

  // Health check
  async function checkHealth() {
    const dot  = document.getElementById("status-dot");
    const txt  = document.getElementById("status-text");
    try {
      const r = await fetch("/health");
      const d = await r.json();
      if (d.model_loaded) {
        dot.className = "dot green"; txt.textContent = "API online · model loaded";
      } else {
        dot.className = "dot red"; txt.textContent = "API online · model NOT loaded (run train.py)";
      }
    } catch {
      dot.className = "dot red"; txt.textContent = "API offline";
    }
  }

  // Allow Enter (without shift) to classify
  document.addEventListener("DOMContentLoaded", () => {
    checkHealth();
    document.getElementById("sms-input").addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); classify(); }
    });
  });
</script>
</body>
</html>
"""

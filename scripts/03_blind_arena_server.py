#!/usr/bin/env python3
"""Step 3: Localhost-only Blind A/B Preference Arena & Live Draft Playground (http://127.0.0.1:4291)."""
from __future__ import annotations

import json
import os
import random
import re
import secrets
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
import tinker
from tml_renderers import chat, renderers, tinker as tml_tinker

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
RUNS_DIR = ROOT / "runs"
ARENA_DIR = ROOT / "arena"
ARENA_DIR.mkdir(exist_ok=True)
RATINGS_PATH = ARENA_DIR / "ratings.json"
PORT = 4291

VOICE_SYSTEM = os.getenv(
    "VOICE_SYSTEM_PROMPT",
    "You are a clear, direct, thoughtful human writer with natural sentence variety, "
    "grounded concrete details, and zero AI cliches or em dashes.",
)

_SC = None
_SAMPLERS: dict[str, tuple] = {}


def list_runs() -> list[dict]:
    out = []
    for p in sorted(RUNS_DIR.glob("run_*.json"), reverse=True):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("final_ckpt"):
                out.append(d)
        except Exception:
            pass
    return out


def _get_run_seed(run_tag: str) -> int:
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "_", run_tag)
    sp = ARENA_DIR / f"seed_{safe_tag}.json"
    if sp.exists():
        return int(json.loads(sp.read_text(encoding="utf-8"))["seed"])
    seed = secrets.randbits(64)
    sp.write_text(json.dumps({"seed": seed}), encoding="utf-8")
    return seed


def build_blind_deck() -> tuple[list[dict], dict]:
    runs = list_runs()
    if not runs:
        return [], {}
    d = runs[0]
    run_tag = d["run_tag"]
    trained = {r["id"]: r for r in d.get("eval_trained", [])}
    base = {r["id"]: r for r in d.get("eval_base", [])}
    rng = random.Random(_get_run_seed(run_tag))
    matches, key = [], {}
    for idx, (eid, tr) in enumerate(trained.items(), 1):
        if eid not in base:
            continue
        mid = f"{run_tag}:M{idx:02d}"
        if rng.random() < 0.5:
            ma, mb, da, db = f"Trained ({run_tag})", f"Base ({d['base_model']})", tr["draft"], base[eid]["draft"]
            oa, ob = tr.get("overlap") or {}, base[eid].get("overlap") or {}
        else:
            ma, mb, da, db = f"Base ({d['base_model']})", f"Trained ({run_tag})", base[eid]["draft"], tr["draft"]
            oa, ob = base[eid].get("overlap") or {}, tr.get("overlap") or {}
        matches.append({
            "match_id": mid, "title": tr["title"], "format": tr["format"], "prompt": tr["prompt"],
            "draft_a": da, "draft_b": db, "overlap_a": oa, "overlap_b": ob,
        })
        key[mid] = {"model_a": ma, "model_b": mb}
    return matches, key


def generate_live(run_tag: str, mode: str, text: str, temp: float = 0.95) -> str:
    global _SC
    runs = {r["run_tag"]: r for r in list_runs()}
    if run_tag not in runs:
        raise ValueError(f"Unknown run_tag: {run_tag}")
    m = runs[run_tag]
    if _SC is None:
        _SC = tinker.ServiceClient()
    if run_tag not in _SAMPLERS:
        r = renderers.Qwen38.disable_thinking() if "Qwen3.8" in m["base_model"] else renderers.Inkling2()
        samp = _SC.create_sampling_client(model_path=m["final_ckpt"])
        if hasattr(samp, "result"):
            samp = samp.result(timeout=60)
        _SAMPLERS[run_tag] = (samp, r, m["base_model"])
    samp, r, base_model = _SAMPLERS[run_tag]

    if mode == "notes":
        prompt = f"Turn these rough notes into a clean, natural essay passage in your voice (no bullets, no em dashes). Output ONLY the passage.\n\nROUGH NOTES:\n{text}"
    elif mode == "rewrite":
        prompt = f"Rewrite this stiff draft into direct, natural prose. Keep every concrete fact while thoroughly reworking sentence structure and phrasing (no em dashes). Output ONLY the passage.\n\nSTIFF DRAFT:\n{text}"
    elif mode == "essay":
        prompt = f"Write a ~260-word natural essay passage in your voice on:\n{text}\n\nNo em dashes or stock cliches. Output ONLY the passage."
    else:
        prompt = text

    msgs = chat.OpenAIMessage.from_openai_chat_dicts([
        {"role": "system", "content": VOICE_SYSTEM},
        {"role": "user", "content": prompt},
    ])
    spans, _ = r.render_for_completion(msgs)
    toks = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
    if "Inkling-2" in base_model and not (len(toks) >= 2 and toks[-2:] == [200001, 200004]):
        toks = toks + [200001, 200004]
    stop_toks = r.stop() if callable(getattr(r, "stop", None)) else [200010, 200006]
    out = samp.sample(
        prompt=tinker.types.ModelInput.from_ints(toks),
        num_samples=1,
        sampling_params=tinker.types.SamplingParams(max_tokens=900, temperature=temp, top_p=0.95, stop=stop_toks),
    ).result(timeout=90)
    return re.sub(r"<\|[^|]+\|>", "", r.tokenizer.decode(out.sequences[0].tokens)).strip()


HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Blind A/B Arena &amp; Live Playground</title>
<style>body{font-family:-apple-system,sans-serif;background:#FAF8F4;color:#191815;max-width:1040px;margin:28px auto;padding:0 20px}
.card{background:#fff;border:1px solid #E5DFD2;border-radius:16px;padding:20px;margin-bottom:18px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.col{border:1px solid #E5DFD2;border-radius:12px;padding:14px;white-space:pre-wrap;font-family:Georgia,serif;line-height:1.6}
button{padding:8px 14px;border-radius:999px;border:1px solid #D5CFC2;background:#fff;cursor:pointer;font-weight:600;margin-right:6px}
button.primary{background:#1F5E3B;color:#fff;border-color:#1F5E3B}textarea{width:100%;min-height:110px;padding:10px;border-radius:10px;border:1px solid #D5CFC2}
.meta{font-size:12px;color:#5A5A55;margin-top:8px}.warn{color:#B83B22;font-weight:600}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:10px}
input.note{flex:1;min-width:220px;padding:8px 10px;border-radius:8px;border:1px solid #D5CFC2;font-size:13px}select.stars{padding:7px 10px;border-radius:8px;border:1px solid #D5CFC2}</style></head>
<body><h1>Weekend Model — Blind A/B Arena &amp; Playground</h1>
<div class="card"><h3>Live Draft Playground</h3>
<select id="model"></select> <select id="mode"><option value="notes">Rough Notes → Prose</option><option value="rewrite">Rewrite Stiff Draft</option><option value="essay">Net-New Essay</option><option value="raw">Raw Prompt</option></select>
<button class="primary" onclick="gen()">Generate</button><br><br>
<textarea id="inp" placeholder="Paste rough notes, a stiff draft, or a topic..."></textarea>
<div id="out" class="col" style="margin-top:12px;min-height:80px">Output appears here...</div></div>
<div class="card"><div style="display:flex;justify-content:space-between;align-items:center"><h3>Blind A/B Evaluation</h3><button class="primary" onclick="reveal()">Reveal Models</button></div>
<div id="board"></div><div id="matches"></div></div>
<script>
let M=[], R={}, REV=null;
async function init(){const [d,r,ms]=await Promise.all([fetch('/api/deck').then(x=>x.json()),fetch('/api/ratings').then(x=>x.json()),fetch('/api/models').then(x=>x.json())]);
M=d;R=r;document.getElementById('model').innerHTML=ms.map(x=>`<option value="${esc(x.run_tag)}">${esc(x.run_tag)}</option>`).join('');render();}
async function saveRating(id,patch){R[id]=Object.assign({},R[id]||{},patch);await fetch('/api/rate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.assign({match_id:id},R[id]))});render();}
async function reveal(){REV=await fetch('/api/reveal').then(x=>x.json());render();}
async function gen(){const out=document.getElementById('out');out.textContent='Generating on Tinker...';
const res=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({run_tag:document.getElementById('model').value,mode:document.getElementById('mode').value,text:document.getElementById('inp').value})}).then(x=>x.json());
out.textContent=res.output||('Error: '+res.error);}
function esc(s){return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');}
function ovBadge(o){if(!o||o.max_copied_words===undefined)return '';return o.flagged_copy?`<span class="warn">Overlap alert: ${o.max_copied_words}w copied (${o.copied_sentences} sents)</span>`:`Overlap check: clean (max ${o.max_copied_words}w match)`;}
function render(){document.getElementById('board').innerHTML=REV?`<pre>${esc(JSON.stringify(REV.summary,null,2))}</pre>`:'';
document.getElementById('matches').innerHTML=M.map(m=>{const r=R[m.match_id]||{};return `<div class="card"><strong>${esc(m.title)}</strong> (${esc(m.format)})
<div class="grid"><div class="col"><b>${REV?esc(REV.key[m.match_id].model_a):'Draft A'}</b>\n\n${esc(m.draft_a)}<div class="meta">${ovBadge(m.overlap_a)}</div></div>
<div class="col"><b>${REV?esc(REV.key[m.match_id].model_b):'Draft B'}</b>\n\n${esc(m.draft_b)}<div class="meta">${ovBadge(m.overlap_b)}</div></div></div>
<div class="row"><button class="${r.choice==='A'?'primary':''}" onclick="saveRating('${m.match_id}',{choice:'A'})">Pick A</button>
<button class="${r.choice==='tie'?'primary':''}" onclick="saveRating('${m.match_id}',{choice:'tie'})">Tie</button>
<button class="${r.choice==='B'?'primary':''}" onclick="saveRating('${m.match_id}',{choice:'B'})">Pick B</button>
<select class="stars" onchange="saveRating('${m.match_id}',{stars:Number(this.value)||null})"><option value="">Quality ★</option>${[5,4,3,2,1].map(n=>`<option value="${n}" ${r.stars===n?'selected':''}>${n}/5 ★</option>`).join('')}</select>
<input class="note" placeholder="Quick note (e.g. repeated old story, nailed voice)..." value="${esc(r.note||'')}" onchange="saveRating('${m.match_id}',{note:this.value})" /></div></div>`;}).join('');}
init();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _is_trusted_host(self) -> bool:
        return (self.headers.get("Host") or "").strip().lower() in {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}

    def _is_trusted_local_post(self) -> bool:
        if not self._is_trusted_host():
            return False
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin and origin not in {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}:
            return False
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        return ctype == "application/json"

    def do_GET(self):
        if not self._is_trusted_host():
            self._send(403, b'{"error":"forbidden host"}')
            return
        matches, key = build_blind_deck()
        if self.path == "/":
            self._send(200, HTML.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/deck":
            self._send(200, json.dumps(matches).encode())
        elif self.path == "/api/models":
            self._send(200, json.dumps([{"run_tag": r["run_tag"]} for r in list_runs()]).encode())
        elif self.path == "/api/ratings":
            self._send(200, RATINGS_PATH.read_bytes() if RATINGS_PATH.exists() else b"{}")
        elif self.path == "/api/reveal":
            ratings = json.loads(RATINGS_PATH.read_text()) if RATINGS_PATH.exists() else {}
            stats = defaultdict(lambda: {"wins": 0, "losses": 0, "ties": 0})
            for mid, info in key.items():
                ch = ratings.get(mid, {}).get("choice")
                if ch == "A":
                    stats[info["model_a"]]["wins"] += 1; stats[info["model_b"]]["losses"] += 1
                elif ch == "B":
                    stats[info["model_b"]]["wins"] += 1; stats[info["model_a"]]["losses"] += 1
                elif ch == "tie":
                    stats[info["model_a"]]["ties"] += 1; stats[info["model_b"]]["ties"] += 1
            self._send(200, json.dumps({"key": key, "summary": dict(stats)}).encode())
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if not self._is_trusted_local_post():
            self._send(403, b'{"error":"forbidden origin, host, or content-type"}')
            return
        try:
            ln = int(self.headers.get("Content-Length", "0"))
            if ln <= 0 or ln > 65536:
                self._send(413, b'{"error":"invalid payload size"}')
                return
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
        except Exception:
            self._send(400, b'{"error":"malformed JSON body"}')
            return
        if self.path == "/api/rate":
            if "match_id" not in body:
                self._send(400, b'{"error":"missing match_id"}')
                return
            ratings = json.loads(RATINGS_PATH.read_text()) if RATINGS_PATH.exists() else {}
            cur = ratings.get(body["match_id"], {})
            if "choice" in body:
                cur["choice"] = body["choice"]
            if "stars" in body:
                cur["stars"] = body["stars"]
            if "note" in body:
                cur["note"] = str(body["note"])[:500]
            ratings[body["match_id"]] = cur
            RATINGS_PATH.write_text(json.dumps(ratings, indent=2), encoding="utf-8")
            self._send(200, b'{"ok":true}')
        elif self.path == "/api/generate":
            try:
                out = generate_live(body["run_tag"], body.get("mode", "notes"), body["text"])
                self._send(200, json.dumps({"output": out}).encode())
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}).encode())
        else:
            self._send(404, b'{"error":"not found"}')


if __name__ == "__main__":
    print(f"Blind A/B Arena & Playground live at http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

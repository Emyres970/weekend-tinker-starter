#!/usr/bin/env python3
"""Step 1: Prepare clean SFT and on-policy Contrastive DPO datasets from local Markdown/text files.

Synthetic prompts are generated ONLY on the input side (rough bullet notes, short topic briefs,
and stiff AI drafts). Every assistant target stays 100% untouched human prose from your local folder.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from google import genai
import tinker
from tml_renderers import chat, renderers, tinker as tml_tinker

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_SYSTEM = os.getenv(
    "VOICE_SYSTEM_PROMPT",
    "You are a clear, direct, thoughtful human writer with natural sentence variety, "
    "grounded concrete details, and zero AI cliches or em dashes.",
)

STRAY_RE = re.compile(r"^(?:photo:|image:|caption:|credit:|originally published|subscribe)", re.I)


def clean_paragraphs(text: str) -> list[str]:
    text = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)  # strip YAML frontmatter
    paras = []
    for block in re.split(r"\n\s*\n", text):
        s = block.strip()
        if not s or s.startswith("#") or STRAY_RE.search(s):
            continue
        if len(s.split()) < 14 and not re.search(r'[.?!]["”’\')\]]*$', s):
            continue
        paras.append(s)
    return paras


def chunk_document(path: Path, min_words: int = 120, target_words: int = 260) -> list[dict]:
    paras = clean_paragraphs(path.read_text(encoding="utf-8", errors="ignore"))
    chunks: list[dict] = []
    buf: list[str] = []
    wcount = 0
    for p in paras:
        pw = len(p.split())
        if wcount + pw > target_words + 90 and wcount >= min_words:
            txt = "\n\n".join(buf)
            cid = hashlib.sha1(f"{path.name}:{len(chunks)}:{txt[:80]}".encode()).hexdigest()[:12]
            chunks.append({"id": cid, "title": path.stem, "text": txt, "words": len(txt.split())})
            buf, wcount = [p], pw
        else:
            buf.append(p)
            wcount += pw
    if wcount >= min_words:
        txt = "\n\n".join(buf)
        cid = hashlib.sha1(f"{path.name}:{len(chunks)}:{txt[:80]}".encode()).hexdigest()[:12]
        chunks.append({"id": cid, "title": path.stem, "text": txt, "words": len(txt.split())})
    return chunks


def synth_input(client: genai.Client, chunk: dict, task_type: str, cache_dir: Path, synth_model: str) -> dict | None:
    cf = cache_dir / f"{chunk['id']}_{task_type}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    target = chunk["text"]
    w = chunk["words"]
    if task_type == "rough_notes":
        meta = (
            "Convert the passage below into bare, telegraphic, shorthand research notes (5-8 short bullet fragments). "
            "Preserve every concrete detail and number while removing prose transitions. "
            'Return ONLY JSON: {"notes": "- ...\\n- ..."}\n\nPASSAGE:\n' + target
        )
    elif task_type == "brief":
        meta = (
            "Read the passage below and return a concise JSON brief with "
            '"topic" (5-12 words) and "bullets" (3-5 brief factual points). '
            "Return ONLY JSON.\n\nPASSAGE:\n" + target
        )
    else:  # stiff_draft_rewrite
        meta = (
            "Rewrite the passage below into a stiff, overly formal, corporate-sounding draft (tidy topic sentences, "
            "smooth analytical transitions like 'Taken together,' or 'In practice,', balanced clauses, uniform medium sentence lengths). "
            "Preserve every concrete fact and number. "
            'Return ONLY JSON: {"stiff_draft": "..."}\n\nPASSAGE:\n' + target
        )

    for attempt in range(3):
        try:
            resp = client.models.generate_content(model=synth_model, contents=meta)
            m = re.search(r"\{.*\}", (resp.text or "").strip(), flags=re.S)
            if not m:
                continue
            obj = json.loads(m.group(0))
            extra = {}
            if task_type == "rough_notes":
                notes = str(obj.get("notes", "")).strip()
                if len(notes) < 40:
                    continue
                prompt = (
                    f"Turn these rough notes into a natural ~{w}-word essay passage in your voice. "
                    "Keep every concrete detail in flowing prose (no bullet list, no em dashes, no corporate polish). "
                    f"Output ONLY the passage.\n\nROUGH NOTES:\n{notes}"
                )
            elif task_type == "brief":
                topic = str(obj.get("topic", chunk["title"])).strip()
                bullets = obj.get("bullets", [])
                b_txt = "\n".join(f"- {str(b).lstrip('- ').strip()}" for b in bullets) if isinstance(bullets, list) else str(bullets)
                if len(b_txt) < 35:
                    continue
                prompt = (
                    f"Write a natural ~{w}-word essay passage on: {topic}.\n\n"
                    f"Key points:\n{b_txt}\n\n"
                    "Use clean flowing paragraphs with varied sentence rhythm, no em dashes, and no intro throat-clearing. "
                    "Output ONLY the passage."
                )
            else:
                stiff_draft = str(obj.get("stiff_draft", "")).strip()
                if len(stiff_draft.split()) < 70:
                    continue
                prompt = (
                    "Rewrite this stiff, overly formal draft into natural, direct prose. "
                    "Keep every exact fact and number while thoroughly reworking sentence structure, clause order, "
                    "and turns of phrase so it reads cleanly (zero em dashes). Output ONLY the passage.\n\n"
                    f"STIFF DRAFT:\n{stiff_draft}"
                )
                extra["stiff_draft"] = stiff_draft

            rec = {
                "id": f"{chunk['id']}_{task_type}",
                "chunk_id": chunk["id"],
                "task_type": task_type,
                "system": DEFAULT_SYSTEM,
                "prompt": prompt,
                "target_human": target,
                "words": w,
                **extra,
            }
            cf.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            return rec
        except Exception as e:
            if attempt == 2:
                print(f"  [warn synth failed {chunk['id']}_{task_type}]: {e}", flush=True)
            time.sleep(1.0 * (attempt + 1))
    return None


def sample_on_policy_rejections(records: list[dict], base_model: str, cache_path: Path, max_samples: int) -> dict[str, str]:
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [r for r in records if r["id"] not in cache][:max_samples]
    if not todo:
        return cache

    print(f"Sampling {len(todo)} on-policy base rejections from {base_model} on Tinker...", flush=True)
    renderer = renderers.Qwen38.disable_thinking() if "Qwen3.8" in base_model else renderers.Inkling2()
    sc = tinker.ServiceClient()
    samp = sc.create_sampling_client(base_model=base_model)
    if hasattr(samp, "result"):
        samp = samp.result(timeout=60)
    stop_toks = renderer.stop() if callable(getattr(renderer, "stop", None)) else [200010, 200006]

    for i in range(0, len(todo), 16):
        batch = todo[i : i + 16]
        futs = []
        for r in batch:
            msgs = chat.OpenAIMessage.from_openai_chat_dicts([
                {"role": "system", "content": r["system"]},
                {"role": "user", "content": r["prompt"]},
            ])
            spans, _ = renderer.render_for_completion(msgs)
            toks = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
            if "Inkling-2" in base_model and not (len(toks) >= 2 and toks[-2:] == [200001, 200004]):
                toks = toks + [200001, 200004]
            futs.append((r["id"], samp.sample(
                prompt=tinker.types.ModelInput.from_ints(toks),
                num_samples=1,
                sampling_params=tinker.types.SamplingParams(
                    max_tokens=min(560, max(220, int(r["words"] * 1.4))),
                    temperature=0.85,
                    top_p=0.95,
                    stop=stop_toks,
                ),
            )))
        for rid, fut in futs:
            try:
                out = fut.result(timeout=120)
                txt = re.sub(r"<\|[^|]+\|>", "", renderer.tokenizer.decode(out.sequences[0].tokens)).strip()
                cache[rid] = txt
            except Exception as e:
                print(f"  [warn {rid}]: {e}", flush=True)
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=str(ROOT / "data/my_writing"))
    ap.add_argument("--include-demo", action="store_true", help="Include MIT demo essays for dry runs")
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Small")
    ap.add_argument("--synth-model", default="gemini-3.5-flash-lite")
    ap.add_argument("--max-onpolicy", type=int, default=400)
    ap.add_argument("--holdout-frac", type=float, default=0.10, help="Fraction of whole documents held out for unseen testing (when >=4 files)")
    ap.add_argument("--skip-onpolicy", action="store_true", help="Skip Tinker sampling (Tinker-free dry run; still calls Gemini API)")
    args = ap.parse_args()

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise SystemExit("Missing GEMINI_API_KEY in .env (used to synthesize messy input prompts).")

    paths = sorted(Path(args.input_dir).rglob("*.md")) + sorted(Path(args.input_dir).rglob("*.txt"))
    if args.include_demo:
        demo_dir = ROOT / "data/example_demo"
        paths += sorted(demo_dir.glob("*.md"))
    paths = [p for p in paths if p.name != ".gitkeep"]
    if not paths:
        raise SystemExit(f"No .md/.txt files found in {args.input_dir}. Add your writing or pass --include-demo.")

    # Hold out whole documents for unseen evaluation when enough files exist
    rng = random.Random(42)
    shuffled_paths = list(paths)
    rng.shuffle(shuffled_paths)
    holdout_n = max(1, int(round(len(shuffled_paths) * args.holdout_frac))) if (args.holdout_frac > 0 and len(shuffled_paths) >= 4) else 0
    holdout_paths = sorted(shuffled_paths[:holdout_n])
    train_paths = sorted(shuffled_paths[holdout_n:])

    chunks = []
    for p in train_paths:
        chunks.extend(chunk_document(p))
    holdout_chunks = []
    for p in holdout_paths:
        holdout_chunks.extend(chunk_document(p)[:1])
    print(f"Loaded {len(chunks)} train chunks from {len(train_paths)} files (held out {len(holdout_paths)} whole docs / {len(holdout_chunks)} unseen prompts).", flush=True)

    cache_dir = ROOT / "synth_cache"
    data_dir = ROOT / "datasets"
    cache_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    # Create 2 distinct prompt styles per chunk (guaranteed unique cache keys per chunk!)
    jobs = []
    for i, c in enumerate(chunks):
        jobs.append((c, "rough_notes" if i % 2 == 0 else "brief"))
        jobs.append((c, "stiff_draft_rewrite"))

    gc = genai.Client(api_key=gemini_key)
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(synth_input, gc, c, tt, cache_dir, args.synth_model) for c, tt in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res:
                records.append(res)

    if not records:
        raise SystemExit("Dataset synthesis produced 0 valid examples. Check GEMINI_API_KEY and --synth-model.")

    sft_path = data_dir / "sft_train.json"
    sft_path.write_text(json.dumps({
        "total_examples": len(records),
        "by_task": dict(Counter(r["task_type"] for r in records)),
        "examples": records,
    }, indent=2), encoding="utf-8")
    print(f"Saved SFT dataset ({len(records)} examples) -> {sft_path}", flush=True)

    onpol_cache = {}
    if not args.skip_onpolicy:
        if not os.getenv("TINKER_API_KEY", "").strip():
            raise SystemExit("Missing TINKER_API_KEY in .env (or pass --skip-onpolicy for dry run).")
        random.seed(42)
        bn_recs = [r for r in records if r["task_type"] in ("brief", "rough_notes")]
        random.shuffle(bn_recs)
        onpol_cache = sample_on_policy_rejections(
            bn_recs, args.base_model, cache_dir / "onpolicy_rejections.json", args.max_onpolicy
        )

    pairs = []
    for r in records:
        if r["task_type"] == "stiff_draft_rewrite" and r.get("stiff_draft"):
            pairs.append({
                "id": f"anticopy_{r['id']}", "pair_type": "stiff_draft_anticopy",
                "system": r["system"], "prompt": r["prompt"],
                "chosen": r["target_human"], "rejected": r["stiff_draft"],
            })
        if r["id"] in onpol_cache and len(onpol_cache[r["id"]].split()) >= 60:
            pairs.append({
                "id": f"onpol_{r['id']}", "pair_type": "on_policy_base",
                "system": r["system"], "prompt": r["prompt"],
                "chosen": r["target_human"], "rejected": onpol_cache[r["id"]],
            })

    dpo_path = data_dir / "dpo_pairs.json"
    dpo_path.write_text(json.dumps({
        "total_pairs": len(pairs),
        "by_type": dict(Counter(p["pair_type"] for p in pairs)),
        "pairs": pairs,
    }, indent=2), encoding="utf-8")
    print(f"Saved DPO dataset ({len(pairs)} pairs) -> {dpo_path}", flush=True)

    # Save held-out unseen evaluation prompts (never trained on!)
    heldout_prompts = []
    if holdout_chunks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            hfuts = [ex.submit(synth_input, gc, hc, "rough_notes", cache_dir, args.synth_model) for hc in holdout_chunks[:6]]
            for idx, fut in enumerate(concurrent.futures.as_completed(hfuts), 1):
                res = fut.result()
                if res:
                    heldout_prompts.append({
                        "id": f"heldout_{idx:02d}_{res['id']}",
                        "format": "heldout_notes",
                        "title": f"Held-out doc: {res.get('title', 'unseen')}",
                        "prompt": res["prompt"],
                    })
    heldout_path = data_dir / "heldout_eval.json"
    heldout_path.write_text(json.dumps({"heldout_files": [p.name for p in holdout_paths], "prompts": heldout_prompts}, indent=2), encoding="utf-8")
    print(f"Saved held-out unseen eval set ({len(heldout_prompts)} prompts) -> {heldout_path}", flush=True)


if __name__ == "__main__":
    main()

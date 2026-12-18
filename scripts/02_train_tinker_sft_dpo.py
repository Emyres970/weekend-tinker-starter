#!/usr/bin/env python3
"""Step 2: Two-stage Tinker trainer (Stage A: 2-epoch SFT -> Stage B: Contrastive DPO against base outputs).

Built-in safeguards:
  - Pre-run estimated cost cap (--max-usd) using 2.1x custom-DPO token accounting (prep/eval billed separately)
  - 24h auto-expiring Stage-A safety checkpoint (auto-deleted immediately on completion)
  - Checkpoint metadata saved immediately after training (before evals)
  - Cached, retried reference logprobs (batch_size=8, timeout=240s)
  - Automatic style metrics + verbatim training-copy overlap check on unseen & held-out prompts
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
import torch
import torch.nn.functional as F
import tinker
from tml_renderers import chat, renderers, tinker as tml_tinker

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_metrics import compute_training_overlap, score_model_suite, score_overlap_suite

PRICING = {
    "thinkingmachines/Inkling-2-Small": {"pre": 0.30, "samp": 1.00, "train": 1.50},
    "thinkingmachines/Inkling-2-Mini": {"pre": 0.15, "samp": 0.50, "train": 0.75},
    "thinkingmachines/Inkling-2-Mini:peft:65536:free": {"pre": 0.0, "samp": 0.0, "train": 0.0},
    "Qwen/Qwen3.8-27B": {"pre": 0.50, "samp": 3.50, "train": 4.103},
}

DEFAULT_EVAL_PROMPTS = [
    {
        "id": "eval_01_teaching_vs_doing",
        "format": "essay",
        "title": "Why teaching exposes what you barely understand",
        "prompt": "Write a ~250-word essay passage on why trying to explain an idea clearly to a friend immediately exposes gaps you never noticed while reading silently. Stay grounded in concrete everyday moments, no em dashes or AI cliches. Output ONLY the passage.",
    },
    {
        "id": "eval_02_rough_notes_dinner",
        "format": "notes",
        "title": "Expand rough notes on hosting a small dinner",
        "prompt": "Turn these rough notes into a clean ~240-word essay passage (no bullet list, no em dashes):\n- 8-10 people around one table beats a 60-person mixer\n- everyone hears one shared conversation instead of shouting in pairs\n- mixing two different friend groups creates unexpected energy\n- simple home-cooked food lowers the pressure vs fancy venues\n- best dinners end with people lingering past midnight",
    },
    {
        "id": "eval_03_rewrite_language",
        "format": "rewrite",
        "title": "Rewrite stiff draft about learning a new language",
        "prompt": "Rewrite this stiff, overly formal draft into natural, direct prose. Keep every exact fact while thoroughly reworking sentence structure and turns of phrase (no em dashes). Output ONLY the passage.\n\nSTIFF DRAFT:\nTaken together, modern language-learning apps often prioritize daily streak metrics over conversational fluency. When learners optimize for gamified vocabulary quizzes, real-world speaking confidence frequently stalls. In practice, fumbling through fifteen minutes of live conversation with a patient native speaker accelerates comprehension, highlighting how active discomfort drives durable skill acquisition.",
    },
    {
        "id": "eval_04_warm_email",
        "format": "email",
        "title": "Warm reconnection email",
        "prompt": "Write a short, warm, direct email (~130 words) reconnecting with a friend named Jordan after six months, mentioning a recent weekend hike and asking if they want to grab coffee next week. No em dashes, no corporate phrasing. Output ONLY the email body.",
    },
]


def get_renderer(base_model: str):
    if "Qwen3.8" in base_model:
        return renderers.Qwen38.disable_thinking()
    if "Inkling-2" in base_model:
        return renderers.Inkling2()
    raise ValueError(f"Unsupported base_model: {base_model}")


def render_sft_datum(renderer, sys_p: str, usr_p: str, target: str):
    msgs = chat.OpenAIMessage.from_openai_chat_dicts([
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
        {"role": "assistant", "content": target},
    ])
    ex = renderer.render_for_sft(msgs)[0]
    mi, w = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
    toks = mi.to_ints()
    w_list = [float(x) for x in w]
    datum = tinker.types.Datum(
        model_input=tinker.types.ModelInput.from_ints(toks[:-1]),
        loss_fn_inputs={"target_tokens": toks[1:], "weights": w_list[1:]},
    )
    return datum, toks, w_list


def sample_eval(samp, renderer, eval_prompts: list[dict], base_model: str, system_prompt: str, temp: float = 0.95):
    stop_toks = renderer.stop() if callable(getattr(renderer, "stop", None)) else [200010, 200006]
    futs = []
    for ep in eval_prompts:
        msgs = chat.OpenAIMessage.from_openai_chat_dicts([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ep["prompt"]},
        ])
        spans, _ = renderer.render_for_completion(msgs)
        toks = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
        if "Inkling-2" in base_model and not (len(toks) >= 2 and toks[-2:] == [200001, 200004]):
            toks = toks + [200001, 200004]
        futs.append((ep, samp.sample(
            prompt=tinker.types.ModelInput.from_ints(toks),
            num_samples=1,
            sampling_params=tinker.types.SamplingParams(max_tokens=560, temperature=temp, top_p=0.95, stop=stop_toks),
        )))
    rows = []
    for ep, fut in futs:
        out = fut.result(timeout=120)
        txt = re.sub(r"<\|[^|]+\|>", "", renderer.tokenizer.decode(out.sequences[0].tokens)).strip()
        rows.append({"id": ep["id"], "format": ep["format"], "title": ep["title"], "prompt": ep["prompt"], "draft": txt})
    return rows


def compute_ref_logprobs(ref_samp, pairs: list[dict], cache_path: Path, batch_size: int = 8) -> list[tuple[float, float]]:
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [i for i, pr in enumerate(pairs) if pr["id"] not in cache]
    for b_start in range(0, len(todo), batch_size):
        futs = []
        for idx in todo[b_start : b_start + batch_size]:
            pr = pairs[idx]
            for k in ("c", "r"):
                toks, w = pr[f"{k}_toks"], pr[f"{k}_w"]
                pos = [p for p, val in enumerate(w) if val > 0]
                if not pos:
                    futs.append((pr["id"], None, [], []))
                    continue
                first = pos[0]
                fut = ref_samp.compute_logprobs(tinker.types.ModelInput.from_ints(toks), prompt_logprobs_last_n=len(toks) - first)
                futs.append((pr["id"], fut, toks, w[first:]))
        for j in range(0, len(futs), 2):
            pid = futs[j][0]
            vals = []
            for _, fut, toks, tail_w in (futs[j], futs[j + 1]):
                if fut is None:
                    vals.append(0.0)
                    continue
                lps = None
                for attempt in range(3):
                    try:
                        if attempt > 0:
                            fut = ref_samp.compute_logprobs(tinker.types.ModelInput.from_ints(toks), prompt_logprobs_last_n=len(tail_w))
                        lps = fut.result(timeout=240)
                        break
                    except Exception:
                        time.sleep(2 * (attempt + 1))
                if lps is None:
                    raise RuntimeError(f"Reference logprobs failed for {pid}")
                vals.append(sum(float(lp) * float(wt) for lp, wt in zip(lps[-len(tail_w):], tail_w) if lp is not None and wt > 0))
            cache[pid] = vals
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return [(float(cache[pr["id"]][0]), float(cache[pr["id"]][1])) for pr in pairs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Small")
    ap.add_argument("--run-tag", default="my_voice_v1")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--dpo-epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dpo-batch-size", type=int, default=8)
    ap.add_argument("--sft-lr", type=float, default=6.0e-5)
    ap.add_argument("--dpo-lr", type=float, default=1.5e-5)
    ap.add_argument("--dpo-beta", type=float, default=0.07)
    ap.add_argument("--nll-alpha", type=float, default=0.10)
    ap.add_argument("--max-dpo-pairs", type=int, default=620)
    ap.add_argument("--max-usd", type=float, default=10.0)
    ap.add_argument("--sft-path", default=str(ROOT / "datasets/sft_train.json"))
    ap.add_argument("--dpo-path", default=str(ROOT / "datasets/dpo_pairs.json"))
    args = ap.parse_args()

    if not os.getenv("TINKER_API_KEY", "").strip():
        raise SystemExit("Missing TINKER_API_KEY in .env")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_tag):
        raise SystemExit("Invalid --run-tag: use only letters, digits, underscores, and hyphens.")
    if args.base_model not in PRICING:
        raise SystemExit(f"Unsupported --base-model '{args.base_model}'. Supported: {', '.join(PRICING)}")

    t0 = time.time()
    random.seed(2026)
    price = PRICING[args.base_model]
    renderer = get_renderer(args.base_model)
    sc = tinker.ServiceClient()
    runs_dir = ROOT / "runs"
    runs_dir.mkdir(exist_ok=True)

    sft_raw = json.loads(Path(args.sft_path).read_text(encoding="utf-8"))["examples"]
    dpo_raw = json.loads(Path(args.dpo_path).read_text(encoding="utf-8"))["pairs"]
    if not sft_raw:
        raise SystemExit(f"No SFT training examples found in {args.sft_path}. Run 01_prepare_dataset.py first.")
    random.shuffle(sft_raw)
    random.shuffle(dpo_raw)
    dpo_raw = dpo_raw[: args.max_dpo_pairs]

    sft_datums, sft_toks = [], 0
    for e in sft_raw:
        d, toks, _ = render_sft_datum(renderer, e["system"], e["prompt"], e["target_human"])
        if len(toks) <= 2400:
            sft_datums.append(d)
            sft_toks += len(toks)
    if not sft_datums:
        raise SystemExit("All SFT examples exceeded token limit (2400) or dataset is empty.")

    dpo_pairs, dpo_toks = [], 0
    for p in dpo_raw:
        cd, ct, cw = render_sft_datum(renderer, p["system"], p["prompt"], p["chosen"])
        rd, rt, rw = render_sft_datum(renderer, p["system"], p["prompt"], p["rejected"])
        if len(ct) <= 2200 and len(rt) <= 2200:
            dpo_pairs.append({"id": p["id"], "c_datum": cd, "c_toks": ct, "c_w": cw, "r_datum": rd, "r_toks": rt, "r_w": rw})
            dpo_toks += len(ct) + len(rt)

    est_s1 = (sft_toks * args.sft_epochs / 1e6) * price["train"]
    est_s2 = (dpo_toks / 1e6) * (price["pre"] + 2.1 * price["train"] * args.dpo_epochs) if dpo_pairs else 0.0
    print(f"Estimated total cost: Stage A ~${est_s1:.2f} + Stage B ~${est_s2:.2f} = ~${est_s1+est_s2:.2f} (cap ${args.max_usd:.2f})", flush=True)
    if est_s1 + est_s2 > args.max_usd:
        raise RuntimeError("Estimated cost exceeds --max-usd cap; reduce epochs or --max-dpo-pairs.")

    # Stage A: SFT
    tc = sc.create_lora_training_client(base_model=args.base_model, rank=args.rank)
    if hasattr(tc, "result"):
        tc = tc.result(timeout=60)
    total_steps = math.ceil(len(sft_datums) / args.batch_size) * args.sft_epochs
    step_i = 0
    for ep in range(1, args.sft_epochs + 1):
        random.shuffle(sft_datums)
        for bi in range(0, len(sft_datums), args.batch_size):
            batch = sft_datums[bi : bi + args.batch_size]
            step_i += 1
            warmup = max(2, int(0.05 * total_steps))
            lr = args.sft_lr * (step_i / warmup) if step_i <= warmup else (args.sft_lr * 0.1) + 0.5 * (args.sft_lr * 0.9) * (1.0 + math.cos(math.pi * (step_i - warmup) / max(total_steps - warmup, 1)))
            fb = tc.forward_backward(batch, "cross_entropy").result(timeout=300)
            tc.optim_step(tinker.types.AdamParams(learning_rate=lr, weight_decay=0.01)).result(timeout=300)
            if step_i == 1 or step_i % 15 == 0 or step_i == total_steps:
                n_wt = sum(
                    sum(1 for w in (d.loss_fn_inputs["weights"].tolist() if hasattr(d.loss_fn_inputs["weights"], "tolist") else d.loss_fn_inputs["weights"]) if w > 0)
                    for d in batch
                )
                print(f"  [S1 ep={ep} step={step_i}/{total_steps}] loss={float(fb.metrics.get('loss:sum',0))/max(n_wt,1):.4f}", flush=True)

    # Save 24h-TTL Stage-A safety checkpoint (auto-cleaned right after Stage B!)
    s1_ckpt = tc.save_weights_for_sampler(name=f"{args.run_tag}_s1_tmp", ttl_seconds=86400).result(timeout=240).path
    s1_state = tc.save_state(name=f"{args.run_tag}_s1_state_tmp", ttl_seconds=86400).result(timeout=240).path
    print(f"Saved 24h Stage-A checkpoint (recoverable if Stage B fails): {s1_ckpt}", flush=True)
    s1_samp = sc.create_sampling_client(model_path=s1_ckpt)
    if hasattr(s1_samp, "result"):
        s1_samp = s1_samp.result(timeout=60)

    # Stage B: Contrastive DPO against base outputs
    if dpo_pairs:
        ref_lps = compute_ref_logprobs(s1_samp, dpo_pairs, runs_dir / f"ref_lps_{args.run_tag}.json")
        for pr, (rc, rr) in zip(dpo_pairs, ref_lps):
            pr["ref_c"], pr["ref_r"] = rc, rr
        dpo_steps = math.ceil(len(dpo_pairs) / args.dpo_batch_size) * args.dpo_epochs
        dpo_step = 0
        for ep in range(1, args.dpo_epochs + 1):
            random.shuffle(dpo_pairs)
            for bi in range(0, len(dpo_pairs), args.dpo_batch_size):
                b_pairs = dpo_pairs[bi : bi + args.dpo_batch_size]
                dpo_step += 1
                frac = (dpo_step - 1) / max(dpo_steps - 1, 1)
                lr = (args.dpo_lr * 0.15) + 0.5 * (args.dpo_lr * 0.85) * (1.0 + math.cos(math.pi * frac))
                batch_datums, meta = [], []
                for pr in b_pairs:
                    batch_datums.extend([pr["c_datum"], pr["r_datum"]])
                    meta.append((pr["c_w"][1:], pr["r_w"][1:], pr["ref_c"], pr["ref_r"]))

                def loss_fn(data_list, logprobs_list, _meta=meta):
                    losses, accs = [], []
                    for k, (cw, rw, rc, rr) in enumerate(_meta):
                        lpc, lpr = logprobs_list[2 * k], logprobs_list[2 * k + 1]
                        wc = torch.tensor(cw, dtype=lpc.dtype, device=lpc.device)
                        wr = torch.tensor(rw, dtype=lpr.dtype, device=lpr.device)
                        pic, pir = (lpc * wc).sum(), (lpr * wr).sum()
                        delta = (pic - rc) - (pir - rr)
                        losses.append(-F.logsigmoid(args.dpo_beta * delta) + args.nll_alpha * (-pic / wc.sum().clamp_min(1.0)))
                        accs.append(1.0 if float(delta.detach().item()) > 0 else 0.0)
                    tot = torch.stack(losses).mean()
                    return tot, {"loss": float(tot.detach().item()), "acc": sum(accs) / max(len(accs), 1)}

                fb = tc.forward_backward_custom(batch_datums, loss_fn).result(timeout=300)
                tc.optim_step(tinker.types.AdamParams(learning_rate=lr, weight_decay=0.01)).result(timeout=300)
                if dpo_step == 1 or dpo_step % 10 == 0 or dpo_step == dpo_steps:
                    print(f"  [S2-DPO step={dpo_step}/{dpo_steps}] loss={fb.metrics.get('loss',0):.4f} acc={fb.metrics.get('acc',0)*100:.1f}%", flush=True)

    final_ckpt = tc.save_weights_for_sampler(name=f"{args.run_tag}_final").result(timeout=240).path
    print(f"\nSAVED FINAL CHECKPOINT: {final_ckpt}", flush=True)

    # Persist checkpoint metadata IMMEDIATELY before eval so a sampling hiccup never loses the trained model!
    out_p = runs_dir / f"run_{args.run_tag}.json"
    out = {
        "run_tag": args.run_tag,
        "base_model": args.base_model,
        "final_ckpt": final_ckpt,
        "wall_s": round(time.time() - t0, 1),
        "eval_trained": [],
        "eval_base": [],
    }
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Immediately clean up temporary Stage-A files so zero extra storage lingers
    try:
        rc = tinker.RestClient()
        for tmp in (s1_ckpt, s1_state):
            rc.delete_checkpoint_from_tinker_path(tmp).result(timeout=60)
    except Exception as e:
        print(f"  [warn cleaning temp stage-A files]: {e}", flush=True)

    final_samp = sc.create_sampling_client(model_path=final_ckpt)
    if hasattr(final_samp, "result"):
        final_samp = final_samp.result(timeout=60)
    base_samp = sc.create_sampling_client(base_model=args.base_model)
    if hasattr(base_samp, "result"):
        base_samp = base_samp.result(timeout=60)

    sys_p = sft_raw[0]["system"]
    eval_prompts = list(DEFAULT_EVAL_PROMPTS)
    heldout_p = ROOT / "datasets/heldout_eval.json"
    if heldout_p.exists():
        try:
            hp = json.loads(heldout_p.read_text(encoding="utf-8")).get("prompts", [])
            eval_prompts = hp[:4] + eval_prompts
        except Exception:
            pass

    eval_trained = sample_eval(final_samp, renderer, eval_prompts, args.base_model, sys_p)
    eval_base = sample_eval(base_samp, renderer, eval_prompts, args.base_model, sys_p)
    train_texts = [e["target_human"] for e in sft_raw]
    for r in eval_trained:
        r["overlap"] = compute_training_overlap(r["draft"], train_texts)
    for r in eval_base:
        r["overlap"] = compute_training_overlap(r["draft"], train_texts)

    print("Trained style metrics:", json.dumps(score_model_suite([r["draft"] for r in eval_trained])))
    print("Base style metrics:   ", json.dumps(score_model_suite([r["draft"] for r in eval_base])))
    print("Trained copy overlap: ", json.dumps(score_overlap_suite([r["draft"] for r in eval_trained], train_texts)))

    out["wall_s"] = round(time.time() - t0, 1)
    out["eval_trained"] = eval_trained
    out["eval_base"] = eval_base
    out["overlap_summary"] = score_overlap_suite([r["draft"] for r in eval_trained], train_texts)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved run summary -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

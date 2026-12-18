# Weekend Tinker Starter: Fine-Tune Your Own Personal Writing Model

A minimal, weekend-friendly starter kit for fine-tuning and preference-tuning your own writing model using Thinking Machines Lab's [Tinker](https://thinkingmachines.ai/tinker) Python API, with no GPU clusters or ML infrastructure required.

*Built by Timour Kosters as the companion starter repo for "Fine-tune your own AI model this weekend". Independent open-source starter kit; not affiliated with Thinking Machines Lab or Google.*

## TLDR: Hand This Repo to Your Coding Agent

You do not need to read every line of code to try this. Clone this repo, drop 30-100+ of your own unedited `.md` or `.txt` writing samples into `data/my_writing/`, open your coding agent (Claude Code, Codex, Antigravity, Cursor, etc.), and paste these three steps:

1. `"Read this repo's README and scripts/01_prepare_dataset.py. Turn my files in data/my_writing/ into training pairs without altering my writing, and keep a few separate documents held out for testing later."`
2. `"Train a small LoRA using scripts/02_train_tinker_sft_dpo.py. Show me the settings and expected cost before running it."`
3. `"Launch scripts/03_blind_arena_server.py and compare my saved model against the base model on held-out inputs with labels hidden. Also check whether it copies wording from training."`

Also see the official [Tinker Quickstart](https://tinker-docs.thinkingmachines.ai/tinker/quickstart/), which is written specifically so coding agents can read and implement it.

## Requirements
- **Python 3.11+** (required by `tml-renderers`)
- A **Tinker API key** (cloud fine-tuning and serverless model hosting)
- A **Gemini API key** (used only in Step 1 to generate rough-note / brief / stiff-draft input prompts)

## What This Starter Kit Does

1. **Prepares a training + held-out dataset (`scripts/01_prepare_dataset.py`):** Chunks your local Markdown/text essays, holds out whole documents automatically (`--holdout-frac 0.10` when you have 4+ files) into `datasets/heldout_eval.json`, and works backward with Gemini (`gemini-3.5-flash-lite`) to create realistic input prompts (rough bullet notes, topic briefs, and stiff drafts) while keeping **100% of training targets as your own local text**.
2. **Trains a lightweight LoRA adapter in two stages (`scripts/02_train_tinker_sft_dpo.py`):**
   - **Stage A (Supervised Fine-Tuning, 2 epochs):** Adapts the model toward your cadence, pacing, and vocabulary.
   - **Stage B (Contrastive DPO against base outputs):** Pairs your target passages against the base model's own default outputs (and stiff drafts) so the model drops generic phrasing.
   - Includes a **pre-run estimated cost cap (`--max-usd`)** covering estimated training/prefill tokens (prep and evaluation sampling are billed separately), checkpoint persistence prior to evaluation, automatic cleanup of temporary Stage-A files, and an automatic **verbatim training-copy overlap check** on unseen evals.
3. **Evaluates customizable style preferences & copy overlap (`scripts/style_metrics.py`):** Free deterministic local script measuring style preferences (em dashes, stock clichés, negation templates, sentence variety) plus n-gram / sentence copy-overlap checks against your training data.
4. **Runs a local Blind A/B Arena & Live Playground (`scripts/03_blind_arena_server.py`):** Compare your trained model blind (with per-run randomized side order, 1-5★ ratings, quick feedback notes, and overlap badges) against the base model on `http://127.0.0.1:4291` (localhost-only Host/Origin CSRF checks on GET and POST) and test live prompts against your private Tinker checkpoint.

## Approximate Cost & Timing (as of December 2026)

Using `thinkingmachines/Inkling-2-Small` (594B total / 17B active parameters per token, rank 32 LoRA; verify current pricing on Tinker):
- **Dataset prep + on-policy sampling:** ~2 minutes, `~$0.10`
- **Basic supervised fine-tuning (SFT alone, ~1,240 examples):** **`~$4`**
- **Full 2-stage training run (SFT + on-policy DPO):** ~1.5-2 hours, **`~$7-$8`** (excludes exploratory runs and prep/eval calls)
- **Running the finished model on Tinker serverless:** under a tenth of a cent (**`<$0.001`**) per 500-word draft
- **Rate-limited `$0` free-tier experiments:** Pass `--base-model thinkingmachines/Inkling-2-Mini:peft:65536:free` (note: rate-limited at 64K context, prepaid Tinker accounts still require a positive balance on file, and Step 1 still uses a Gemini API key). Also supports paid `thinkingmachines/Inkling-2-Mini` and `Qwen/Qwen3.8-27B`.

## Quickstart

*Non-technical setup note: your coding agent can run all of the commands below for you; expect ~15-20 minutes on first setup and a multi-GB PyTorch download.*

```bash
python3 -m venv .venv   # ensure Python 3.11+
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add TINKER_API_KEY and GEMINI_API_KEY to .env
```

### 1. Add Your Writing
Drop `.md` or `.txt` files you wrote yourself into `data/my_writing/` (this folder is gitignored so your personal drafts are never committed to Git). Three synthetic MIT-licensed demo essays are included in `data/example_demo/` strictly for pipeline dry runs; do not mix them into real voice training.

> **Data hygiene & cloud disclosure:**
> - **Cloud data flow:** Step 1 sends text chunks to the Gemini API (`gemini-3.5-flash-lite`) to generate input prompts, and Step 2 sends formatted training examples to Thinking Machines Lab's Tinker API. Use a **paid Gemini API key** if your writing is private (free-tier Gemini keys may log/train on inputs), and do not place confidential documents in `data/my_writing/`.
> - **Clean inputs:** Prefer writing you authored yourself (or material you have clear rights to use, ideally pre-November 2022 if supplementing with older essays) so generic text does not dilute your voice.

### 2. Build the Training & Preference Datasets
```bash
# Real run (uses only your writing in data/my_writing/):
python scripts/01_prepare_dataset.py --input-dir data/my_writing

# Optional Tinker-free dry run using synthetic demo essays only (still calls Gemini API for prompt synthesis):
# python scripts/01_prepare_dataset.py --input-dir data/example_demo --skip-onpolicy
```

### 3. Train on Tinker (Stage A SFT + Stage B On-Policy DPO)
```bash
python scripts/02_train_tinker_sft_dpo.py \
  --base-model thinkingmachines/Inkling-2-Small \
  --run-tag my_voice_v1 \
  --rank 32 \
  --sft-epochs 2 \
  --dpo-epochs 1 \
  --max-usd 10.0
```

### 4. Launch the Local Blind A/B Arena & Playground
```bash
python scripts/03_blind_arena_server.py
# Open http://127.0.0.1:4291 in your browser
```

## Licensing Note
This repository's code and synthetic demo files are licensed under the **MIT License**. Upstream base models (e.g., `thinkingmachines/Inkling-2-Small`, `Qwen/Qwen3.8-27B`) and third-party Python dependencies are governed by their own respective licenses and terms of service.

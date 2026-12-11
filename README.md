# Weekend Tinker Starter: Train Your Own Personal Style Model

A minimal, weekend-friendly starter kit for fine-tuning and preference-tuning an open-weights language model on your own writing using Thinking Machines Lab's [Tinker](https://thinkingmachines.ai/tinker) API, with no GPU clusters or ML infrastructure required.

*Independent community starter kit; not affiliated with Thinking Machines Lab or Google.*

## Requirements
- **Python 3.11+** (required by `tml-renderers`)
- A **Tinker API key** (cloud fine-tuning and serverless model hosting)
- A **Gemini API key** (used only in Step 1 to generate rough-note / brief / stiff-draft input prompts)

## What This Starter Kit Does

1. **Prepares a training dataset (`scripts/01_prepare_dataset.py`):** Chunks your local Markdown/text essays and works backward to create realistic input prompts (rough bullet notes, topic briefs, and stiff drafts) while keeping **100% of training targets as your own local text**.
2. **Trains a lightweight LoRA adapter in two stages (`scripts/02_train_tinker_sft_dpo.py`):**
   - **Stage A (Supervised Fine-Tuning, 2 epochs):** Adapts the model toward your cadence, pacing, and vocabulary.
   - **Stage B (On-Policy Contrastive DPO):** Pairs your target passages against the base model's own default outputs (and stiff drafts) so the model drops generic phrasing.
   - Includes a **pre-run estimated cost cap (`--max-usd`)** covering estimated training/prefill tokens (prep and evaluation sampling are billed separately), checkpoint persistence prior to evaluation, and automatic cleanup of temporary Stage-A files.
3. **Evaluates customizable style preferences (`scripts/style_metrics.py`):** Free deterministic local script (runnable directly via CLI or imported by Step 2) measuring configurable style preferences: em dashes, stock clichés, negation templates, and sentence-length variety.
4. **Runs a local Blind A/B Arena & Live Playground (`scripts/03_blind_arena_server.py`):** Compare your trained model blind (with a private per-run randomized side order) against the base model on `http://127.0.0.1:4291` (localhost-only Host/Origin CSRF checks on GET and POST) and test live prompts against your private Tinker checkpoint.

## Approximate Cost & Timing (as of December 2026)

Using `thinkingmachines/Inkling-2-Small` (594B total / 17B active parameters per token, rank 32 LoRA; verify current pricing on Tinker):
- **Dataset prep + on-policy sampling:** ~2 minutes, `~$0.10`
- **Final 2-stage training run (~1,200–1,400 SFT examples, ~600 DPO pairs):** ~1.5–2 hours, **`~$7–$8`** (excludes exploratory runs and prep/eval calls)
- **Running the finished model on Tinker serverless:** under a tenth of a cent (**`<$0.001`**) per 500-word draft

## Quickstart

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
> - **Cloud data flow:** Step 1 sends text chunks to the Gemini API to generate input prompts, and Step 2 uploads formatted training examples to Thinking Machines Lab's Tinker API. Do not place sensitive or confidential documents in `data/my_writing/` unless you are comfortable sending them to those APIs.
> - **Clean inputs:** Prefer writing you authored yourself (or material you have clear rights to use, ideally pre-November 2022 if supplementing with older essays) so generic text does not dilute your voice.

### 2. Build the Training & Preference Datasets
```bash
# Real run (uses only your writing in data/my_writing/):
python scripts/01_prepare_dataset.py --input-dir data/my_writing

# Optional offline/pipeline dry run using synthetic demo essays only:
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

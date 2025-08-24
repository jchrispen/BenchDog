Got it 👍 — here’s the complete `README.md` with everything consolidated, ready to drop into your repo:

````markdown
# Portable AI Model Benchmarking CLI

`bench.py` is a portable command-line tool for benchmarking large language models across different backends (currently **Ollama** and **OpenAI**, with stubs for vLLM and Hugging Face).  

It measures:
- **Throughput** (tokens/sec)
- **Time To First Token (TTFT)**
- **Latency per token (p50/p95)**
- **CPU/GPU utilization**
- **Memory / VRAM usage**

Artifacts are placed into a timestamped folder named with the provider, model, 
and key params. For example:

./20250823-213500_ollama_llama3.1_8b-instruct-q4_K_M_in256_out512_t0.2/

Contents:
- results.jsonl
- summary.csv
- plots/*.png (if enabled)

---

## Installation

```bash
git clone <this-repo>
cd <this-repo>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
````

---

## Usage

```bash
python bench.py --provider ollama --model MODEL_NAME --max_new_tokens 128 --trials 3 --warmup 1
```

Options:

* `--prompt_file FILE` : custom prompt input (default: built-in coding prompt)
* `--input_tokens N`   : approximate input size
* `--temperature F`    : sampling temperature
* `--stop TOKENS`      : comma-separated stop strings
* `--seed INT`         : determinism hint (provider support varies)
* `--no-plots`         : skip matplotlib plots
* `--record_power`     : sample GPU power draw (NVIDIA only)
* `--outdir DIR`       : where artifacts are written

See `python bench.py --help` for all flags.

---

## Example Benchmarks

Below are **two example runs per model** using the [Ollama](https://ollama.ai) provider.
Each uses 1 warmup and 2 measured trials.
You can adjust `--max_new_tokens` and `--input_tokens` to simulate different workloads.

### DeepSeek Coder v2 (16B lite, instruct, q4\_K\_M)

**Short generation (128 tokens):**

```bash
python bench.py \
  --provider ollama \
  --model deepseek-coder-v2:16b-lite-instruct-q4_K_M \
  --max_new_tokens 128 \
  --trials 2 --warmup 1
```

**Longer generation (512 tokens, padded input 256):**

```bash
python bench.py \
  --provider ollama \
  --model deepseek-coder-v2:16b-lite-instruct-q4_K_M \
  --input_tokens 256 \
  --max_new_tokens 512 \
  --trials 2 --warmup 1
```

---

### Qwen2.5 Coder (3B instruct, q4\_K\_M)

**Quick check (64 tokens):**

```bash
python bench.py \
  --provider ollama \
  --model qwen2.5-coder:3b-instruct-q4_K_M \
  --max_new_tokens 64 \
  --trials 2 --warmup 1
```

**Balanced run (256 tokens output, 128 tokens input):**

```bash
python bench.py \
  --provider ollama \
  --model qwen2.5-coder:3b-instruct-q4_K_M \
  --input_tokens 128 \
  --max_new_tokens 256 \
  --trials 2 --warmup 1
```

---

### LLaMA 3.1 (8B instruct, q4\_K\_M)

**Coding-style benchmark (256 tokens):**

```bash
python bench.py \
  --provider ollama \
  --model llama3.1:8b-instruct-q4_K_M \
  --max_new_tokens 256 \
  --trials 2 --warmup 1
```

**Extended prompt + generation (512 input + 256 output):**

```bash
python bench.py \
  --provider ollama \
  --model llama3.1:8b-instruct-q4_K_M \
  --input_tokens 512 \
  --max_new_tokens 256 \
  --trials 2 --warmup 1
```

---

### Mistral (7B instruct, q4\_K\_M)

**Lightweight run (128 tokens):**

```bash
python bench.py \
  --provider ollama \
  --model mistral:7b-instruct-q4_K_M \
  --max_new_tokens 128 \
  --trials 2 --warmup 1
```

**Heavier run (256 input + 512 output):**

```bash
python bench.py \
  --provider ollama \
  --model mistral:7b-instruct-q4_K_M \
  --input_tokens 256 \
  --max_new_tokens 512 \
  --trials 2 --warmup 1
```

---

## Outputs

After a run, you’ll see:

```
Provider   Model                 Trials  Toks/sec mean  …  Cold TTFT (ms)
ollama     llama3.1:8b-instruct  2       75.20          …  180.4
```

Artifacts:

* `./results.jsonl`
* `./summary.csv`
* `./plots/*.png` (if enabled)

---

## Self-Test Mode

Verify the tool itself without any provider:

```bash
python bench.py --selftest --trials 1 --warmup 1
```

This runs a dummy provider and confirms JSON/CSV/plots are produced.

---

```

# SnowballCost

Code and data for the paper *SnowballCost: A Systematic Measurement of the Impact of
Ultra-Long Responses on Large Language Model Inference Services* (Findings of EACL 2027).

SnowballCost measures what ultra-long responses cost an inference service. An elephant
request is a request whose response runs to a large fraction of the model's context
window, up to 1M tokens. The repository contains:

- a load generator that mixes normal chat requests (prompts and response lengths drawn from
  WildChat-1M or LMSYS-Chat-1M) with a controlled fraction of elephant requests and logs every
  request on the client side, while polling the engine's metrics endpoint on the server side;
- a single-request benchmark and a single-stream client for 128K to 1M outputs;
- the fit of the decode-time model T = T0 + c L + d L^2 (L is the output length), from which
  the break length L* = c/d follows;
- held-out prediction against baselines, the batched and continuous-arrival predictions;
- the scripts that draw the paper figures;
- the per-request logs and fitted results behind the reported tables and figures (`data/`,
  described field by field in [DATA.md](DATA.md)).

## Layout

| Path | Contents |
|---|---|
| `src/client_loadgen.py` | Mixed-workload load generator (burst, closed-loop or Poisson arrival) |
| `src/engines.py` | Streaming OpenAI-compatible client with per-request timestamps |
| `src/kv_probe.py` | Poller that writes the engine's Prometheus metrics (KV usage, running, waiting) to CSV |
| `src/arrival_processes.py`, `src/sampler.py`, `src/trace_schema.py` | Arrival schedules, prompt sampling, per-request record schema |
| `src/hf_engine.py` | HuggingFace Transformers reference engine (eager and FlashAttention-2) |
| `src/dataset_adapters/` | Builders of the `lengths_<dataset>_tokens.csv` prompt tables |
| `run_single_user_bench.py` | Single-request length sweep on HF, vLLM or SGLang |
| `tools/single_stream_client.py` | Single-stream probe for 128K to 1M outputs |
| `tools/fit_cost_model.py` | Fit of the decode-time model, device-count and variant comparisons |
| `tools/baselines.py` | Held-out prediction (Tables 2 and 3) |
| `tools/continuous_sim.py` | Discrete-event simulation of continuous batching with the per-step cost model |
| `tools/predict_continuous_arrival.py` | Batched-form calibration on an equal-length grid, then prediction of continuous-arrival cells |
| `plots/` | Figure scripts |
| `scripts/refetch_prompts.py` | Re-fetch prompt text from the source datasets |
| `data/` | Released logs and results, see [DATA.md](DATA.md) |

## Install

The client, analysis and plotting code runs on CPU with Python 3.10 or later:

```bash
pip install -r requirements.txt
```

The serving engines run on the GPU node. The paper used these versions:

| Stack | Versions |
|---|---|
| vLLM | `vllm==0.11.0`, `torch==2.8.0+cu129`, `transformers==4.57.3`, `flash-attn==2.8.3`, V1 engine (`VLLM_USE_V1=1`), Python 3.10 |
| SGLang | `sglang==0.5.3`, `torch==2.8.0`, `transformers==4.56.1`, `flash-attn==2.8.0`, default FlashInfer attention and sampling backends |
| HuggingFace reference | `attn_implementation` set to `eager` or `flash_attention_2` |

A few cells in the paper (the A800 against H800 GPU-type comparison, the Qwen3.5-397B sweep and
the LMSYS-Chat-1M cell) used vLLM 0.19.1, as the paper states.

```bash
# vLLM environment
pip install vllm==0.11.0 torch==2.8.0 transformers==4.57.3
# SGLang environment (separate)
pip install "sglang[all]==0.5.3" torch==2.8.0 transformers==4.56.1
```

Serving settings unless stated otherwise: bfloat16 weights, `kv_cache_dtype=auto`, chunked
prefill with `max_num_batched_tokens=8192`, prefix caching on, CUDA graphs on. Example:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct-1M --tensor-parallel-size 4 \
    --max-model-len 1010000 --gpu-memory-utilization 0.92 --port 8000
```

Qwen2.5 checkpoints ship a `generation_config.json` with `repetition_penalty: 1.05`. vLLM 0.11.0
applies it by default and SGLang does not. To compare the two engines under the same sampler,
pass `--extra-body '{"repetition_penalty": 1.0}'` (load generator and single-request benchmark)
or `--repetition-penalty 1.0` (single-stream client).

## Build the prompt tables

The load generator and the single-request benchmark read `dataset/lengths_<name>_tokens.csv`
(columns `dataset, prompt_text, answer_text, prompt_len, answer_len, source_row,
prompt_sha256`). Build it from the Hugging Face dataset; LMSYS-Chat-1M is gated, so accept its
terms and run `huggingface-cli login` first.

```bash
python -m src.dataset_adapters.wildchat --tokenizer Qwen/Qwen2.5-72B-Instruct \
    --src allenai/WildChat-1M --out dataset/lengths_wildchat_tokens.csv --limit 10000
python -m src.dataset_adapters.lmsys_chat1m --tokenizer Qwen/Qwen2.5-72B-Instruct \
    --src lmsys/lmsys-chat-1m --out dataset/lengths_lmsys_chat1m_tokens.csv --limit 10000
```

## Run a single-request sweep

One request at a time with EOS suppressed (`ignore_eos`, `min_tokens == max_tokens`), after a
two-request warmup. With a vLLM or SGLang server running:

```bash
python run_single_user_bench.py --engine vllm --model Qwen/Qwen2.5-7B-Instruct-1M \
    --endpoint http://localhost:8000 --lengths_csv dataset/lengths_wildchat_tokens.csv \
    --max_ctx 131072 --normal-targets 1000,2000,3000,4000,5000 \
    --elephant-targets 5000,36000,67000,98000,128000 --out_dir out/single_user
```

`--engine hf_eager` or `--engine hf_fa2` runs the HuggingFace reference in-process (no
endpoint; add `--hf-dtype bfloat16`). For the 128K to 1M sweeps:

```bash
python tools/single_stream_client.py --endpoint http://localhost:8000 --engine vllm \
    --model Qwen/Qwen2.5-7B-Instruct-1M --out out/vllm_ultralong.json \
    --lengths 131072,262144,524288,786432,1000000 --repetition-penalty 1.0
```

## Run a mixed-workload cell

A burst cell as in Section 5.4 (1,000 requests, 1% elephants at the full context window):

```bash
python -m src.client_loadgen --engine vllm --endpoint http://localhost:8000 \
    --model Qwen/Qwen2.5-72B-Instruct --dataset wildchat \
    --lengths_csv dataset/lengths_wildchat_tokens.csv \
    --num_requests 1000 --concurrency 500 --p_elephant 0.01 --elephant_output_ratio 1.0 \
    --max_ctx 131072 --seed 2025 --metrics_url http://localhost:8000/metrics \
    --out_dir out/multi_user
```

For the Poisson cells add `--arrival-process poisson --rate-rps 1 --duration-s 900`. For a
reasoning model add `--model-class reasoning`, which runs each elephant in two phases (thinking
with `</think>` banned, then a natural-length answer of at most
`--reasoning-final-answer-budget` tokens). Each run writes `requests_<tag>.ndjson` (one record
per request) and, with `--metrics_url`, `kv_<tag>.csv`.

## Fit the decode-time model

```bash
python tools/fit_cost_model.py \
    data/sec5_3_threshold_lengths/table1_coefficients/qwen2.5-72b_a100x4_vllm_penalty_off_ladder.json \
    --label "72B A100x4 vLLM penalty off"
```

Several files given together are pooled into one fit. `--tp-sweep <dir>` fits each `tp<G>/`
subdirectory and reports the device-count scaling of c; `--json-out` saves the result.

## Reproduce the tables

Tables 2 and 3 (held-out prediction against the linear, generic quadratic and Vidur-style
random-forest baselines):

```bash
S=data/sec5_3_threshold_lengths; F=data/sec5_2_single_request/fig3b_qwen2.5-7b-1m_128k_to_1m
python tools/baselines.py \
    --sweep "vLLM 7B-1M A800x4=$F/vllm_a800x4.json" \
    --sweep "SGLang 7B-1M A800x4=$F/sglang_a800x4.json" \
    --sweep "vLLM 7B-1M A100x1=$S/table2_heldout/qwen2.5-7b-1m_a100x1_vllm_131k_to_786k.json" \
    --table3-sweep "vLLM 7B-1M A800x4" \
    --extra-point $S/table3_baselines/vllm_a800x4_65k_test_point.json \
    --profile $S/table3_baselines/vidur_style_random_forest_short_regime.json \
    --profile-key raw_points.off --out baselines.json
```

Prediction of a Poisson cell from the per-step model (calibrated on the cell without elephants):

```bash
P=data/sec5_4_shared_serving/poisson_72b
python tools/continuous_sim.py --calib-cell $P/p0 --cell p0.01=$P/p0.01 \
    --d 2.72e-8 --kv-cap 1266720 --out continuous_sim.json
```

`tools/predict_continuous_arrival.py` takes an equal-length grid (`--grid`), a prefill probe
(`--prefill-probe`) and continuous-arrival cells (`--cell NAME=NDJSON`) from your own runs and
predicts every request of each cell.

## Regenerate the figures

| Figure | Command |
|---|---|
| Figure 1, token-limit trends | `python plots/plot_model_token_trends.py --out-dir figs` |
| Figure 3a, four engines to 128K | see below |
| Figure 3b, 128K to 1M | `python plots/plot_single_request.py ultralong --sweep vllm=$F/vllm_a800x4.json --sweep sglang=$F/sglang_a800x4.json --out figs/fig_ultralong_single_user.pdf` |
| Figure 4, system dynamics | see below |
| Appendix, reasoning models | `python plots/plot_single_request.py reasoning --panel "gpt-oss-120b=$R/gpt-oss-120b_vllm_a800x4.csv" --panel "Qwen3-235B-A22B=$R/qwen3-235b-a22b-thinking_vllm_a800x8.csv" --out figs/single_user_reasoning.pdf` |
| Appendix, elephant cost under contention | see below |
| Appendix, mixed-workload sweeps | see below |
| Appendix, A800 against H800 | `python plots/plot_hardware_compare.py --cell A800=data/appendix_hardware_a800_vs_h800/a800x8 --cell H800=data/appendix_hardware_a800_vs_h800/h800x8 --out-dir figs` |
| Appendix, continuous arrival | `python plots/plot_arrival_ablation.py --cell <cell dir> --out figs/steady_throughput.pdf` (the cell of this figure is not in `data/`, see DATA.md) |

with `F=data/sec5_2_single_request/fig3b_qwen2.5-7b-1m_128k_to_1m` and
`R=data/sec5_2_single_request/appendix_reasoning_models`.

```bash
# Figure 3a
A=data/sec5_2_single_request/fig3a_qwen2.5-7b-1m_four_engines
python plots/plot_single_request.py four-engine --csv hf_eager=$A/hf_eager.csv \
    --csv hf_fa2=$A/hf_fa2.csv --csv vllm=$A/vllm.csv --csv sglang=$A/sglang.csv \
    --out figs/fig_inference_time_7b.pdf

# Figure 4 (burst and Poisson panels)
B=data/sec5_4_shared_serving/burst_72b
T=wildchat_vllm_Qwen--Qwen2.5-72B-Instruct_a-burst_n1000_p0.010_l1.000_no512_20260517-210028
P=data/sec5_4_shared_serving/poisson_72b/p0.01
TP=wildchat_vllm_Qwen--Qwen2.5-72B-Instruct_a-poisson_r1.00_d900_p0.010_l1.000_no512_20260729-220539
python plots/plot_kv_panel.py --burst-requests $B/eta_sweep_p0.01_session_20260517/requests_$T.ndjson \
    --burst-kv $B/eta_sweep_p0.01_session_20260517/kv_$T.csv \
    --poisson-requests $P/requests_$TP.ndjson --poisson-kv $P/kv_$TP.csv \
    --out figs/figure6_qwen25_system_dynamics_burst_poisson.png

# Figure 5: elephant inference time per elephant fraction (also prints the slowdown ratios of Section 5.4,
# relative to the p_ele=0.001 cell)
python plots/plot_mixed_vs_single.py --mixed-dir $B/eta_sweep_p0.01_session_20260517 \
    --mixed-dir $B/pele_sweep_eta1.0_session_20260517 --mixed-dir $B/pele_eta_grid_session_20260729 \
    --kv-capacity 1266720 --out figs/fig_mixed_vs_single.pdf --summary-out mixed_vs_single.json

# Mixed-workload sweeps (p_ele sweep and eta sweep)
python plots/plot_main_compact.py \
    --plong-dir $B/pele_sweep_eta1.0_session_20260517 --plong-dir $B/pele_sweep_eta1.0_session_20260521 \
    --eta-dir $B/eta_sweep_p0.01_session_20260521 --eta-dir $B/eta_sweep_p0.01_session_20260517 \
    --out-dir figs
```

## Re-fetch prompts

The released logs contain no prompt or response text, because WildChat-1M and LMSYS-Chat-1M
are distributed under their own terms. Logs written by this version of the code carry
`source_row` (row index in the dataset's train split) and `prompt_sha256` for every request, and
`scripts/refetch_prompts.py` streams the source dataset once and recovers the text:

```bash
python scripts/refetch_prompts.py out/multi_user/requests_<tag>.ndjson --dataset wildchat \
    --out prompts.jsonl
```

The logs in `data/` were collected before these two fields existed, so their prompts cannot be
matched one by one. The load generator samples prompts deterministically (seed 2025) from the
lengths CSV, so rebuilding the CSV and re-running the same command reproduces the same prompt
set, as long as the CSV rows come out in the same order. DATA.md gives the details.

## Citation

```bibtex
@inproceedings{feng2027snowballcost,
  title     = {SnowballCost: A Systematic Measurement of the Impact of Ultra-Long Responses
               on Large Language Model Inference Services},
  author    = {Feng, Xijia},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027}
}
```

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The released logs contain no
text from WildChat-1M or LMSYS-Chat-1M; the prompts remain subject to those datasets' terms.

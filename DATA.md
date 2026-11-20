# SnowballCost data release

This directory holds the per-request logs, request traces and fitted results behind the
tables and figures of the paper. All files are organized by the paper section they back.
Prompt and response text are not included (see "Prompt text" below).

Total size is about 54 MB.

## Directory layout and what each file backs

### `data/sec5_2_single_request/` (Section 5.2, Elephants in Isolation)

| Path | Backs |
|---|---|
| `fig3a_qwen2.5-7b-1m_four_engines/{hf_eager,hf_fa2,vllm,sglang}.csv` | Figure 3a: single-request inference time vs. output length, Qwen2.5-7B-Instruct-1M on one A100-80G, four engines, default samplers. HF Eager stops at 36K and HF FA2 at 67K, the longest lengths that fit in memory. The 1.46x (vLLM) and 1.22x (SGLang) shortfalls at 128K, 1.57x at 36K (HF Eager) and 2.29x at 67K (HF FA2). |
| `fig3b_qwen2.5-7b-1m_128k_to_1m/vllm_a800x4.json`, `sglang_a800x4.json` | Figure 3b (131K to 1M on 4x A800, TP=4, default samplers): the 2.83x and 1.67x shortfalls at 1M. Also the measured column and the calibration points of Table 2 (vLLM and SGLang rows) and the 524K/786K/1M targets of Table 3. |
| `appendix_reasoning_models/gpt-oss-120b_vllm_a800x4.csv`, `qwen3-235b-a22b-thinking_vllm_a800x8.csv` | Appendix figure on reasoning models (1.37x at 118K, 1.31x at 256K). |

### `data/sec5_3_threshold_lengths/` (Section 5.3, Measured Snowball Threshold Lengths)

| Path | Backs |
|---|---|
| `table1_coefficients/qwen2.5-72b_a800x8_vllm_default_sampler.csv` | Table 1, row "Qwen2.5-72B A800x8 (vLLM)" (c = 1.89e-2, d = 2.72e-8, L* = 696K). This file holds 10 length points; refitting it with `tools/fit_cost_model.py` gives c = 0.018783, d = 2.718e-8, L* = 691K. |
| `table1_coefficients/qwen2.5-72b_a800x4_{hf_eager,hf_fa2,sglang}_default_sampler.csv` | Table 1, the HF Eager, HF FA2 and SGLang 72B rows (L* = 29K, 247K, 1.26M). |
| `table1_coefficients/qwen2.5-72b_a800x4_vllm_default_sampler.csv` | The 72B A800x4 vLLM ladder under the default sampler (d = 3.88e-8) quoted in Appendix "Transfer, in numbers", and the isolated-request curve of the mixed-vs-single figure. |
| `table1_coefficients/qwen2.5-72b_a100x4_vllm_penalty_off_ladder.json` | Table 1, row "Qwen2.5-72B A100x4 (vLLM)" with repetition penalty 1.0. |
| `table1_coefficients/qwen2.5-72b_a100x4_vllm_penalty_on_65k.json` | Appendix: the 65K request under the default sampler on 4x A100 (2,188 s against 2,168 s on 4x A800). |
| `table1_coefficients/qwen2.5-7b-1m_a100x1_vllm_penalty_off_ladder.json`, `..._penalty_on_8k.json` | Table 1, row "Qwen2.5-7B-1M A100x1 (vLLM)" (six-point ladder, 2K to 262K), and a same-session 8K check with the penalty on. |
| `table1_coefficients/qwen2.5-7b-1m_a800x4_vllm_short_lengths_512_to_4k.json`, `..._penalty_off_131k_262k.json` | Points of the 11-observation fit for Table 1, row "Qwen2.5-7B-1M A800x4 (vLLM)": five short lengths (512 to 4K, `off` arm) and 131K/262K with penalty 1.0. The other three points (B = 1 at 2K/8K/32K) are in `appendix_batched_form/equal_length_grid_vllm_penalty_off.json`. |
| `table1_coefficients/penalty_off_fits.json` | The fitted c, d, L*, eta_kv for the penalty-off rows, and the two-term break-length split (a/G + b, c_w/d = 326K and 314K, c_ovh/d = 180K and 694K). |
| `table2_heldout/qwen2.5-7b-1m_a100x1_vllm_131k_to_786k.json` | Table 2, rows "vLLM 7B-1M (A100x1)". |
| `table3_baselines/baseline_predictors.json` | Table 3: linear, generic quadratic, random-forest and our predictor on the vLLM 7B-1M sweep, including the fitted intercepts of the generic quadratic. |
| `table3_baselines/vllm_a800x4_65k_test_point.json` | Table 3, the 65K column. |
| `table3_baselines/vidur_style_random_forest_short_regime.json` | Table 3, row "Vidur-style random forest" trained on per-step profiles from 512 to 4K. |
| `device_count_scaling/qwen2.5-72b_vllm_tp{1,2,4,8}.csv`, `gamma_fit.json` | Section 5.3 "Measured device-count scaling": c speeds up 1.58x, 2.33x, 2.66x at G = 2, 4, 8. |
| `kv_read_utilization/kv_read_utilization_profiled.json` | Appendix "KV-utilization profiling": kernel-level KV-read utilization on one A100 for vLLM and SGLang. |
| `gpu_type_transfer/a800_vs_h800_tp1.json` | Section 5.3 "Transfer to unseen settings" and Appendix "GPU type": A800 vs. H800 at TP = 1, vLLM 0.19.1, 8K to 131K. |

### `data/appendix_batched_form/` (Appendix, From Decode Latency to Serving Cost)

| Path | Backs |
|---|---|
| `equal_length_grid_vllm_penalty_off.json` | Table "Decode throughput vs. concurrency", vLLM rows (42.1x, 36.8x, 22.5x), and the 18-cell grid of the batched model. |
| `equal_length_grid_vllm_penalty_off_fit.json`, `equal_length_grid_vllm_coefficients.json` | Batched-form fit: c_step = 5.69e-3, c_seq = 3.52e-5, d = 4.10e-9, all 18 cells within 2.8%, and the 65K held-out cells at concurrency 4 and 16. |
| `equal_length_grid_sglang.json` | Same table, SGLang rows (29.5x, 18.8x). |
| `mixed_length_batches_vllm_0.11.0_penalty_off.json` | The six mixed-length cells on vLLM 0.11.0 (per-sequence form within 3 to 5%). |
| `mixed_length_batches_sglang.json`, `mixed_length_batches_summary.json` | The same six cells on SGLang, and the predictions of the per-sequence and batch-average forms. |

### `data/appendix_hybrid_attention/`

| Path | Backs |
|---|---|
| `hybrid_attention_heldout.json` | Table "Held-out prediction on hybrid-attention models" (gpt-oss-120b and Qwen3.5-397B-A17B), including the KV-footprint constants. |
| `qwen3.5-397b-a17b-fp8_vllm_a800x8.csv` | The Qwen3.5-397B single-request ladder (1K to 131K) used in that table. |

### `data/sec5_4_shared_serving/` (Section 5.4, Elephants' Impact in Shared Serving)

All cells serve Qwen2.5-72B-Instruct on vLLM 0.11.0 with 1,000 requests, WildChat-1M normal
prompts and seed 2025. Each session directory has one `requests_*.ndjson` per cell and a
`config.yaml` with the cell parameters. The file name encodes the cell:
`<dataset>_<engine>_<model>_a-<arrival>_n<N>_p<p_ele>_l<eta>_no512_<timestamp>`.

| Path | Backs |
|---|---|
| `burst_72b/eta_sweep_p0.01_session_20260517/` | p_ele = 0.01, eta = 0.2 to 1.0. The `p0.010_l1.000` cell with its `kv_*.csv` is Figure 4 (system dynamics) and the "Elephant (1%)" and "Normal (1% elephants)" burst rows of Table 4. `server_engine_metrics.ndjson` is the server-side per-request log of this session; the concurrency table in the appendix uses its `p0.010_l0.400` cell. |
| `burst_72b/pele_sweep_eta1.0_session_20260517/` | p_ele = 0, 0.001, 0.005, 0.02, 0.05 at eta = 1.0. The "Normal (no elephants)" burst row of Table 4, the spillover numbers of Section 5.4.1 (normal TTFT p99 18.6 to 21.4 s across 0 to 46 elephants), and the 6- and 21-elephant points (1.37x, 3.63x). |
| `burst_72b/pele_sweep_eta1.0_session_20260521/`, `burst_72b/eta_sweep_p0.01_session_20260521/` | Second sessions of the same sweeps, read together with the 20260517 sessions by the appendix figure "Mixed-workload elephant-fraction latency sweep". |
| `burst_72b/pele_eta_grid_session_20260729/` | p_ele = 0.001, 0.005, 0.02 across eta = 0.1 to 0.8, used for the mixed-vs-single figure and the slowdown-by-elephant-count numbers. |
| `poisson_72b/p0/`, `poisson_72b/p0.01/` | Table 4 Poisson rows (1 req/s for 900 s, TP = 8), the 11.3 to 11.8 s median, the 12.9 to 20.4 s E2E p99, and the first-three-minutes vs. last-three-minutes comparison. Each has a `kv_*.csv` server time series. |
| `summary_poisson_vs_burst_slo.json` | Per-class TTFT/E2E percentiles and SLO attainment for the four cells of Table 4. |
| `summary_elephant_shared_vs_isolated.json` | Appendix "Elephant Cost under Contention": 1.64x at 78K, 2.33x at 128K. |
| `summary_elephant_slowdown_by_pele_eta.json` | Slowdown of elephants by p_ele and eta (1.37x with 6 elephants, 2.33x with 11, 3.63x with 21), with each point's source cell and KV share. |

### Other appendix folders

| Path | Backs |
|---|---|
| `appendix_concurrency_table/gpt-oss-120b_p0.01_eta1.0_session_20260517/` | The gpt-oss-120b row of the concurrency table (requests and server-side `server_engine_metrics.ndjson`; the session's log also holds other models' cells). The Qwen2.5-72B row comes from the `p0.010_l0.400` cell in `sec5_4_shared_serving/burst_72b/eta_sweep_p0.01_session_20260517/`. |
| `appendix_hardware_a800_vs_h800/a800x8/`, `h800x8/` | Figure "Hardware comparison" (Qwen3.5-397B-A17B-FP8, p_ele = 0.01, eta = 0.5, TP = 8). |
| `appendix_lmsys_chat_1m_cell/p0.01/` and `summary_lmsys_vs_wildchat.json` | Appendix "Shared Serving with LMSYS-Chat-1M Prompts" (vLLM 0.19.1): normal TTFT p99 0.28 s, E2E p99 17.0 s, 99.4% SLO attainment. |

## Log schema

### Per-request client records (`requests_*.ndjson`)

One JSON object per line, one line per request, written by `src/client_loadgen.py`.
Times are in seconds, measured on the client with a monotonic clock.

| Field | Meaning |
|---|---|
| `request_id` | Random UUID assigned by the client. |
| `session_id`, `turn_id` | Conversation id and turn index; single-turn cells use `session_id = request_id` and `turn_id = 0`. |
| `engine` | Serving engine (`vllm` or `sglang`). |
| `dataset` | Source dataset of the normal prompts (`wildchat`, `lmsys_chat1m`, `reasoning`). |
| `model` | Served model, with `/` replaced by `--`. |
| `model_class` | `chat` or `reasoning`. |
| `is_elephant`, `user_class` | Whether the request is an elephant; `user_class` is `stress_elephant` or `normal`. |
| `source_row`, `prompt_sha256` | Written by the released load generator only (absent from the logs in `data/`): row of the prompt in the source dataset's train split, and sha256 of the UTF-8 prompt text. Used by `scripts/refetch_prompts.py`. |
| `prompt_len_tokens` | Prompt length in tokens, from the length table the prompt was sampled from. |
| `output_len_tokens`, `observed_output_tokens` | Output tokens actually received. |
| `target_output_tokens`, `max_output_tokens` | Requested output length and the `max_tokens` cap sent to the engine. |
| `output_control_method` | `natural` (the model stops on EOS or at `max_tokens`) or `eos_suppression` for elephants (`ignore_eos` with `min_tokens = max_tokens`, so the engine decodes exactly the target length). |
| `suppression_target` | Which token class is suppressed (`none` for normal requests). |
| `arrival_time` | Scheduled send time relative to the start of the cell (0 for every request in a burst cell). |
| `arrival_process` | `burst` or `poisson`. |
| `ttft_c`, `ttft_s` | Time to first token, from send to first streamed token (both fields hold the same client value). |
| `decode_c` | Time from first to last streamed token. |
| `e2e_c` | Time from send to last token. |
| `tbt_s` | Mean time between tokens, `decode_c / output_len_tokens`. |
| `early_exit` | Whether the client cut the stream early (false in all released cells). |
| `sampling_params` | Sampling parameters sent with the request. |
| `thinking_tokens`, `final_answer_tokens`, `phase1_*`, `phase2_*` | Reasoning-model split into the thinking phase and the answer phase; null for chat models. |
| `scenario`, `tokenizer`, `metadata` | Unused in the released cells (null). |
| `hardware_id` | Set to null in the release. |

In the burst cells of `sec5_4_shared_serving/burst_72b/`, normal requests are capped at
512 output tokens (`max_output_tokens = 512`, `normal_output_target: 512` in `config.yaml`)
and stop naturally below that cap. The Poisson cells use the same setting.

### Server-side time series (`kv_*.csv`)

Polled from the engine's Prometheus `/metrics` endpoint during the cell.

| Column | Meaning |
|---|---|
| `t` | Poll time, monotonic clock of the client host (seconds). Subtract the first value to get time since start. |
| `num_requests_running`, `num_requests_waiting`, `num_requests_swapped` | Engine scheduler queues. |
| `kv_cache_usage` | Fraction of the GPU KV cache in use (vLLM `vllm:kv_cache_usage_perc`). |
| `num_used_tokens`, `cache_hit_rate`, `gen_throughput`, `avg_queue_latency` | SGLang gauges; NaN on vLLM. |
| `total_retracted_reqs`, `num_preemptions_total` | Preempted or retracted requests (cumulative). |
| `prompt_tokens_total`, `generation_tokens_total`, `request_success_total` | Cumulative counters. |
| `prefix_cache_hit_tokens`, `prefix_cache_miss_tokens` | Prefix-cache counters. |

NaN means the engine does not expose the metric.

### Server-side per-request log (`server_engine_metrics.ndjson`)

One JSON object per finished request, read from vLLM's request-level metrics.

| Field | Meaning |
|---|---|
| `request_id` | Engine-side id (`chatcmpl-...`). |
| `finish_reason` | `stop` or `length`. |
| `prompt_tokens`, `generation_tokens` | Token counts as seen by the engine. |
| `queue_s`, `prefill_s`, `decode_s`, `inference_s`, `ttft_s`, `jct_s` | Engine-side durations: time in queue, prefill, decode, prefill plus decode, time to first token, and job completion time. |
| `ts_wall`, `arrival_mono`, `iteration_mono` | Wall-clock time of the record and arrival time. |
| `queued_mono`, `scheduled_mono`, `first_token_mono`, `last_token_mono` | Engine monotonic timestamps of each lifecycle event. |

### Single-request ladders (`*.csv`)

Written by `run_single_user_bench.py`, one row per request, run at concurrency 1.

| Column | Meaning |
|---|---|
| `engine` | `hf_eager`, `hf_fa2`, `vllm` or `sglang`. |
| `type` | `normal` (length drawn from the real chat distribution) or `elephant`. |
| `prompt_len_tokens` | Prompt length in tokens. |
| `target_output_tokens` | Requested output length; the engine decodes exactly this many tokens. The cost-model fit uses this column. |
| `actual_output_tokens` | Client-side count of streamed tokens; it can undercount on some responses and is kept only as a health check. |
| `retokenized_output_tokens`, `server_prompt_tokens` | Present in newer files: output length after retokenizing the text, and the engine's prompt token count. |
| `ttft_s`, `decode_s`, `e2e_s` | Time to first token, decode time, end to end (seconds). |
| `error` | Empty on success. |
| `source_row`, `prompt_sha256` | Written by the released `run_single_user_bench.py` only; same meaning as in the request records. |

### Single-request JSON ladders (`*_a800x4.json`, `*_ladder.json`, `*_131k_to_786k.json`)

Written by `tools/single_stream_client.py`, a list of records:

| Field | Meaning |
|---|---|
| `engine`, `config` | Engine and configuration label. |
| `target` | Requested output length. |
| `completion_tokens` | Output tokens reported by the engine's usage block (authoritative). |
| `n_chunks` | Number of streamed chunks (not a token count). |
| `finish_reason`, `ok_exact_length` | Should be `length` and true. |
| `ttft_s`, `decode_s`, `tpot_s`, `decode_tok_per_s` | Time to first token, decode time, time per output token, decode throughput. |
| `repetition_penalty` | Written by the released client only: the repetition_penalty sent in the request body, or null when the engine default was used. |
| `error` | Null on success. |

### Batched grids (`equal_length_grid_*.json`, `mixed_length_batches_*.json`)

| Field | Meaning |
|---|---|
| `L_out`, `batch` | Output length per request and number of concurrent requests. |
| `lengths`, `cell` | For mixed cells, the list of per-request output lengths and a cell label. |
| `wall_s` | Wall time from first send to last completion. |
| `per_request_s` | Per-request completion times (mixed cells). |
| `completed`, `errors`, `exact` | Requests completed, failed, and finished at exactly the requested length. |
| `total_tokens`, `tok_per_s` | Output tokens and aggregate output throughput. |
| `rep`, `extra_body` | Repetition index and extra request fields (for example `repetition_penalty: 1.0`). |

### Fit and summary files

Fit files (`penalty_off_fits.json`, `gamma_fit.json`, `*_fit.json`, `baseline_predictors.json`,
`hybrid_attention_heldout.json`) give, per configuration, the fitted `c` (s/token), `d`
(s/token^2), optional intercept `T0`, `L_star = c/d`, `r2`, the number of points `n`, and the
prediction error at each held-out length as (predicted - measured) / measured.
Summary files under `sec5_4_shared_serving/` give per-class percentiles (`ttft_p50`,
`ttft_p99`, `e2e_p50`, `e2e_p99`) and SLO pass fractions per cell. Where a summary names a
source file, only the base name is kept; the same base name appears in this tree.

## Prompt text

The logs contain no prompt or response text. WildChat-1M and LMSYS-Chat-1M are distributed
under their own terms, so prompts must be fetched from the original datasets.

Records written by the released load generator carry `source_row` (row index in the
dataset's `train` split) and `prompt_sha256` (sha256 of the UTF-8 last user turn).
`scripts/refetch_prompts.py` matches on these keys.

None of the records in this release carry either key. They were collected before the keys
were added, and the length tables they were sampled from kept no row index. These prompt sets
can be regenerated only as a set: rebuild the length table from the dataset with the released
adapter, then rerun the sampler with the seed in each `config.yaml` (2025). The single-request
ladders send short fixed prompts (the 128K to 1M sweeps and the penalty-off ladders send
the single user turn "Write an extremely long, detailed technical essay."), so their timing does
not depend on prompt content.

## Not included

* The figure "Steady-state cell" (normal requests completed per minute with resident
  elephants) and its numbers (normal TTFT p99 0.76 s). The per-request logs for this cell are
  not in the released archive.
* Table "Length distribution of real workloads". The percentiles were computed from the raw
  Hugging Face datasets; the per-dataset token counts are not released. The table can be
  recomputed with the released length-table builder and tokenizer named in the paper.
* The intro figure on model output-length trends: its inputs are published model limits listed
  in the plotting script itself.
* Prompt and response text, host names, file system paths and job identifiers, which were
  removed from every record and summary.

# Data dictionary

`records/` preserves original CSV column names and full numerical precision. `PROVENANCE.json` maps each distributed record to its archived source hash. Row order is preserved because some archived bootstrap programs consume a shared RNG stream in endpoint order. No sampling or parameter choice is changed for this release.

| Field/pattern | Meaning |
| --- | --- |
| `sample_id` | Prompt identifier within the named setting/split; not globally unique. Pair original/new within setting and split. |
| `stage`, `split` | Calibration versus independent test/validation; historical `test` labels denote the corresponding independent-validation records where specified in the paper. |
| `design`, `parameter`, `condition` | Original or modified configuration, its parameter, and generation role. Consult the relevant frozen configuration. |
| `U`, `M`, `W` | Standard unwatermarked, mechanism-matched, and watermarked generation roles. |
| `metric__w_minus_u`, `metric__m_minus_u`, `metric__w_minus_m` | Per-prompt signed contrast for the named metric and configuration. Delta J follows the paper's similarity definitions; it is not an additive raw-score decomposition. |
| `old_mu_delta_j`, `new_mu_delta_j` | Original/new per-prompt M-U Delta J for ExpEdit/C4. Empty/`None` entries are invalid for that endpoint and are not zero. |
| `nll` | Saved per-token negative log-likelihood metric; no scoring model is run by this distribution. |
| `rouge_l_f1`, repetition and `distinct_*` | Saved overlap, repetition and diversity metrics; their changes do not establish overall answer quality. |
| `auroc`, `fpr`, `tpr`, `threshold` | Detector performance and calibration-frozen decision threshold. Higher score is more W-like; classification uses `score >= threshold`. |
| `repeat`, `seed_run`, `seed_count` | Repeated responses within a prompt. Three saved scores are averaged within prompt/class before detection evaluation. |
| `fp`, `tp`, `n_m`, `n_w` | False positives, true positives, and effective prompt counts in each class. Each version uses its own M negatives. |
| `old_d`, `new_d` in S28a | Signed original/new per-prompt contrast. S28a averages prompt-level absolute values and is exploratory, distinct from Table 2's absolute overall mean. |
| `J_W_U_run0` ... `run4` | Saved Jaccard similarities of the same W with five U answers. No text is included. |
| `UU_A_ten_pairs`, `UU_B_ten_pairs` | Shared within-five-U average over ten pairs in the two analyses. |
| `tokens_per_second`, `elapsed_seconds`, `generated_tokens_excluding_terminal_eos` | Saved per-call throughput, timed seconds and numerator token count. Timing denominators include EOS generation; numerator excludes a terminal EOS. |
| `pair_order`, `group_id`, `pair_id` | Interleaved execution schedule; repetitions and order strata remain clustered within prompt. |
| `*_ci*`, `ci*_lower`, `ci*_upper` | Confidence interval columns. Use the interval level stated for the analysis, not one inferred from a neighboring table. |
| `assets/<basename>` | Anonymous replacement of a historical filesystem path, not an included external asset. |

`CSV_SCHEMA.json` lists all distributed CSV columns and row counts. Numerical JSON records have these schemas:

- `data/detection_response_scores.json`: one response score per setting/version/stage/prompt/repeat/class, with status. Statuses and missing scores are retained so endpoint-specific exclusions can be reconstructed.
- `data/timing_records.json`: one saved timed call with counts, duration, version and scheduling identifiers; generated token IDs are deliberately absent.
- `data/noop_pair_checks.json`: saved per-pair equality flags and processor-call counters; the original token/text sequences are absent.
- `data/pf_c4_analysis_order.json`: original endpoint order, frozen target reference and RNG settings, used to preserve the original bootstrap stream.

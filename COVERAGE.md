# Coverage of this numerical review distribution

| Material | Coverage level | Location |
| --- | --- | --- |
| Four Table 2 primary estimates and confidence intervals | Recomputed from paired prompt-level numerical inputs | `replay.py`; `records/hqa/`, `records/pf_c4/`, `records/expedit_c4/analysis/test/` |
| HQA selected configurations | Reproduced ordering from frozen calibration candidate tables | `code/replay_hqa.py` |
| S21 eight detection rows | Both saved-summary reassembly and independent score aggregation/classification | `extras/s21/`; `data/detection_response_scores.json` |
| ExpEdit/C4 subsequent timing and order strata | Recomputed prompt-cluster statistics from 240 numeric timing records | `data/timing_records.json` |
| Single-U/five-U interpretation | Arithmetic reconstruction from saved per-prompt pairwise similarities | `records/delta_j_pairing/per_prompt_comparison.csv` |
| S28a | Recomputed saved-pair descriptive arithmetic | `extras/s28a/` |
| Three score-processing Table 1 audit counts | Saved boolean-record recount; original executions are not repeated | `data/noop_pair_checks.json` |
| Full six-implementation Table 1 audit | Historical records/configuration and inspectable reference code | `expected/TABLE1_ARCHIVED.json`; `config/`; `reference_code/` |
| Simulation, Holm families, multi-key/temperature/length/truncation/precision and other component summaries | Archived numerical tables and relevant reference code; no blanket automated replay claim | `records/supplement/`; `records/reproduction/figure25/` |
| Full text/token reconstruction, original generation, new scoring and live timing | Outside the scope of this distribution | Source assets are documented in `SOURCE_ASSETS.md` |

All coverage levels distinguish newly executed statistical operations from historical evidence. Neither the old server acceptance nor this package's numerical acceptance certifies regeneration of all original experiments.

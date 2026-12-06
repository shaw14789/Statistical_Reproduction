# Statistical reproduction materials 

This repository provides saved numerical inputs, statistical replay scripts, configuration records, and reference code for the accompanying manuscript. See COVERAGE.md for the scope of reproduction. Original input text, generated responses, token sequences, tokenizer files, and model weights are not redistributed.

## Quick start

Use Python 3.10 or later and NumPy. No GPU, PyTorch, tokenizer, network connection, or language-model download is needed for the default replay.

```text
python -m pip install -r requirements.txt
python -X utf8 -B replay.py --verify-only
python -X utf8 -B replay.py --output ../review_replay_results
```

Run the commands from the extracted directory. The output directory must be new and outside the extracted package. Existing outputs are never overwritten. Using `-B` prevents Python bytecode files from being added to the package. The script verifies the manifest, recomputes the results below, compares against frozen references using an absolute tolerance of 1e-12, and confirms that package inputs remain unchanged. Inspect the resulting `ACCEPTANCE.json`; an actual successful run ends with `status: PASS`. Expected results are comparison references, not replay outputs.

## What the default replay does

| Manuscript result | Inputs and operation | Output |
| --- | --- | --- |
| HQA parameter selection and the two Table 2 HQA intervals | Archived inference code applied to calibration candidate tables and 160 paired prompt effects per method | `HQA_SELECTION_AND_PRIMARY.json` |
| PF/C4 Table 2 interval | 160 paired prompt effects, original endpoint order and bootstrap RNG consumption | `TABLE2.json`, `PF_C4_ENDPOINTS.json` |
| ExpEdit/C4 Table 2 interval | 159 complete pairs from 160 planned prompts; original paired bootstrap | `TABLE2.json` |
| Table S21, eight detection rows | Reassemble saved summaries, then independently average the three saved response scores within prompt/class and apply frozen calibration thresholds | `S21_summary_reassembly/`, `S21_INDEPENDENT_FROM_SCORES.json` |
| ExpEdit/C4 subsequent batch=1 timing | 240 saved durations/token counts, clustered into 20 prompts, with original execution-order strata | `EXPEDIT_C4_TIMING.json` |
| Single-U versus five-U Delta J explanation | Recompute both contrasts from 160 saved sets of pairwise similarities | `DELTA_J_PAIRING.json` |
| Table 1, three score-processing no-op audits | Recount saved per-pair equality flags and processor-call counts | `TABLE1_ARCHIVED_COUNT_RECHECK.json` |
| Exploratory Table S28a | Recalculate saved per-prompt absolute-contrast arithmetic | `S28a.json` |

Table 2 uses `abs(mean(original M-U)) - abs(mean(new M-U))`, retaining the sign of each prompt contrast before averaging. It is not the mean of per-prompt absolute reductions. The two HQA results use 97.5% Bonferroni simultaneous intervals; C4 results use separate 95% intervals. Prompt is the independent sampling unit. A smaller target contrast does not establish overall output-quality improvement.

## Coverage boundaries

This is a derived distribution of numerical statistical inputs. The full internal server archive remains separate. This package does not regenerate language-model responses, rerun a detector or quality-scoring model, reconstruct text/token-level measures, repeat a timing benchmark, or re-execute all six implementation audits. In particular:

- The complete historical six-implementation audit is retained in `expected/TABLE1_ARCHIVED.json`. Default replay recounts the three specified no-op archives; it does not turn historical selector/trajectory/random-input evidence into new execution evidence.
- HQA candidate ordering is reproduced from the saved calibration qualification, Pareto-status and adverse-endpoint tables. This does not rerun model scoring or recompute every upstream calibration interval/Pareto flag from raw answers.
- Detection replay uses saved response scores and the thresholds fixed during calibration. Within each version, only prompts with all three valid scores in both M and W are retained. Original ExpEdit/C4 has 159 prompts per class; its new version has 160. Other S21 settings have 160 per class. Detection uses each version's own M negatives and is descriptive across versions.
- Delta J pairing replay starts from saved similarities; it does not recompute Jaccard from answer text or rerun every historical confidence interval and Holm family.
- Timing replay recomputes statistics from durations and token counts. Historical checks of sequence equality, GPU occupancy and implementation equivalence are not repeated by this entry.
- Other component, simulation, sensitivity and supplementary tables in `records/` are archived numerical evidence. Their presence is not a claim that the default entry recalculates every table. The simulation definition and other implementations are available for inspection under `reference_code/`.

`COVERAGE.md` and `DATA_DICTIONARY.md` explain the records. `PROVENANCE.json` records source and distribution hashes for copied/derived files. Original numerical precision is preserved. Historical paths in configuration and reference-code defaults are replaced with `assets/<basename>`; these strings denote external assets, not files included in this package. New manifest hashes authenticate the derived distribution. Historical hashes retained inside protocol records identify original assets, not the newly derived configuration files.

## Source assets and reference code

No external model/data asset is needed for the default numerical replay. For source-data provenance and the conditions on obtaining third-party material, see `SOURCE_ASSETS.md` and `SOURCE_DATA_PROVENANCE.json`. The absence of text/tokenizer assets means this package cannot by itself reproduce generation or text-derived scoring. No blanket redistribution permission is asserted for upstream datasets or model assets.

`reference_code/` provides inspectable implementation and historical-analysis snapshots. Dependencies and external inputs for those historical scripts are not installed by `requirements.txt`; they are not the supported quick-start entry. Filesystem defaults have been anonymized and may need explicit configuration if those scripts are adapted. Third-party credits in source code remain intact. See `THIRD_PARTY_NOTICES.md`.

## File integrity and review access

`SHA256SUMS` lists every package member except itself. `MANUSCRIPT_BINDING.json` identifies the separately submitted manuscript by hashes. Recompute the ZIP hash against the supplied sidecar before extraction. The companion acceptance record reports an actual run of this derived distribution; earlier server acceptance is not substituted for that run.

The statistical reproduction materials are available at https://github.com/shaw14789/Statistical_Reproduction. Manuscript files are supplied separately. The repository provides saved numerical inputs and statistical replay code; it does not regenerate responses, rerun scoring models, or repeat timing experiments. Before citing a final release, update the manuscript binding to the submitted version and use a fixed release or commit link.


## Version history and acceptance

`PROVENANCE.json`, `VALIDATION.json` and the original binding retained under `records/` describe the earlier 26 November 2026 distribution. They are historical evidence. `REPACKAGING_RECORD.json` identifies this journal-adaptation step; code and numerical inputs are preserved byte for byte. A newly generated companion acceptance receipt, distributed alongside the ZIP, records actual execution of this copy and must not be confused with the historical validation file. MANUSCRIPT_BINDING.json identifies the author-approved submission materials prepared on 6 December 2026, including the verified repository access and funder-role statement. If those files change before submission, update the binding and integrity manifest again.

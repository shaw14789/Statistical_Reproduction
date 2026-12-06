# Source assets and access boundaries

The default numerical replay is self-contained after NumPy is installed. No source text, generated answer text, token sequences, tokenizer files or model weights are redistributed in this copy.

| Asset | Recorded source | Status in this distribution |
| --- | --- | --- |
| Processed HQA/HQA2 inputs | https://github.com/rochanaph/fact-eval-wllm ; `master` commit `faf94610eedd1e208500c32e829ba6201f671b41` | Numeric observations and IDs only. Source-file identity evidence is in `SOURCE_DATA_PROVENANCE.json`. The processing repository's Apache-2.0 declaration is not a blanket license for upstream medical text. |
| Processed C4 input | MarkLLM `dataset/c4/processed_c4.json`, https://github.com/THU-BPM/MarkLLM | Numeric observations, sample IDs and recorded source hashes only. Exact upstream text rights/revisions are not inferred from MarkLLM's code license. |
| Alpaca setting | https://github.com/tatsu-lab/stanford_alpaca | Archived component-summary records only. Provider data terms are separate from code terms. |
| Llama-2 assets | https://huggingface.co/meta-llama/Llama-2-7b-hf | Model/tokenizer hashes and protocol descriptors only; no model or tokenizer assets are included. Obtain external assets through the official provider under its terms. |
| Meditron and Qwen settings | https://github.com/epfLLM/meditron ; https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Saved metrics and implementation configuration records only. This package does not claim recovery of every historical model revision. |

Source identity, access eligibility, and permission to redistribute are different questions. This distribution avoids redistributing the above text/model assets; it does not certify their terms or promise standalone regeneration of the original experiments. It preserves the numerical evidence needed for the advertised statistical replay.

## Reuse and licensing

This copy is supplied for peer-review inspection. No new blanket software/data license has been assigned. It does not relicense third-party software, data, model assets, copyright notices or upstream contributions. Third-party dependencies are installed separately and remain subject to their own licenses. A public reusable release would need the authors' own licensing decision and any necessary upstream permissions.

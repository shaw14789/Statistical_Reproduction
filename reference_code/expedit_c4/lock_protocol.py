import csv
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import torch
import transformers

from common import CONDITIONS, MODEL, ROOT, code_hashes, load, now, save, sha256


def main():
    assert not (ROOT / 'PROTOCOL_LOCKED.json').exists(), 'Never overwrite locked protocol'
    assert load(ROOT / 'audits/implementation.json')['passed']
    assert load(ROOT / 'audits/statistical_unit_checks.json')['passed']
    assert not list((ROOT / 'generation/calibration').glob('p*.json'))
    assert not list((ROOT / 'generation/test').glob('p*.json'))
    dataset = load(ROOT / 'data/prompts.json')
    assert len(dataset) == 200
    assert [row['split'] for row in dataset] == ['calibration'] * 40 + ['test'] * 160
    actual = load(ROOT / 'provenance/model_hashes.json')['sha256']
    p9 = (ROOT / 'provenance/P9_MODEL_DATA_PROVENANCE.md').read_text()
    expected = dict(re.findall(r'\| `([^`]+)` \| `([0-9a-f]{64})` \|', p9))
    assert expected and all(actual[name] == digest for name, digest in expected.items())
    seed_rows = list(csv.DictReader((ROOT / 'data/RNG_MAPPING.csv').open()))
    assert len(seed_rows) == 600
    assert len({int(row['base_seed']) for row in seed_rows}) == 600
    assert not ({int(row['u_seed']) for row in seed_rows} & {int(row['m_seed']) for row in seed_rows})
    payload = {'status': 'locked', 'created_utc': now(), 'new_plan_not_historical_preregistration': True,
        'question': 'HQA tau=0.90 fixed transfer to Llama-2/C4; decrease in absolute overall M-U Delta J',
        'conditions': CONDITIONS, 'model': str(MODEL), 'model_hashes': actual,
        'tokenizer': 'Local P9 SentencePiece LlamaTokenizer, use_fast=False; vocab=32000, BOS=1, EOS=2',
        'dataset_sha256': sha256(ROOT / 'data/prompts.json'), 'rng_sha256': sha256(ROOT / 'data/RNG_MAPPING.csv'),
        'historical_prompt_sources_sha256': sha256(ROOT / 'data/historical_prompt_sources.json'),
        'selection_audit_sha256': sha256(ROOT / 'data/selection_audit.json'),
        'calibration_sample_ids': list(range(40)), 'test_sample_ids': list(range(40, 200)),
        'source_lines_1based': [row['source_line_1based'] for row in dataset],
        'formal_output_budget': 3000, 'calibration_outputs': 600, 'test_outputs': 2400,
        'repeats': [0, 1, 2], 'max_new_tokens': 256,
        'temporary_outputs': {'count': 5, 'max_tokens': 32, 'saved': 'generation/preflight',
                              'purpose': 'model interface and detector equivalence only; no selection by effect'},
        'common_config': {'dtype': 'bfloat16', 'attention': 'sdpa', 'temperature': 1.0,
            'outer_top_k': 0, 'outer_top_p': 1.0, 'repetition_penalty': 1.0,
            'no_repeat_ngram_size': 0, 'prompt_template': 'exact saved C4 prompt, no chat wrapper; tokenizer adds BOS',
            'stop_rule': 'All five conditions stop individually at first EOS or 256 new tokens. Finished rows remain in batched forward but no subsequent tokens or scores are retained. Random vectors are consumed once per outer step until all rows stop.',
            'tau': 0.90, 'min_k': 1, 'max_k': 0, 'old_top_k': 12, 'key': 42, 'pseudo_length': 256},
        'only_target_difference': 'Old vs new: fixed top-k12 vs smallest probability-ranked support reaching mass 0.90. Shared raw float32 softmax of bfloat16 logits, full vocabulary, no outer filtering, identical exponential selector and normalization convention.',
        'sorting_and_normalization': 'torch.topk for old; descending torch.sort for new; cumulative_before<0.90 selects smallest prefix including crossing token. Race uses log(clamp(U,tiny))/unrenormalized probability; common within-support scale cancels in argmax. Same token-order conventions as saved P8 adaptive_core.py.',
        'rng': {'base': '20261109+repeat*1000003+sample_id', 'u': 'CUDA generator base+224737; one scalar per outer step',
            'm': 'Separate CUDA generator base+104729; fresh length32000 vector per outer step; old/new M share that vector only',
            'w': 'MersenneRNG key42 float32 [256,32000], shared old/new W; CPU shift generator base+13007 draws one offset; cyclic row (offset+position)%256',
            'independence': 'U vs M distinct streams; repeat labels are grouping labels, not shared U/M inputs; each prompt-repeat block reconstructible from seeds, no global RNG carried between blocks'},
        'primary': {'definition': 'delta_d(p)=mean of ALL9 Jaccard(M_i,U_j)-mean of3 unordered Jaccard(U_i,U_j); theta_d=mean_p(delta_d(p)); R=abs(theta_old)-abs(theta_new)',
            'word_definition': 'set(re.findall(r"\\b\\w+\\b", text.casefold())); no stemming; empty union=0 but empty/nonword output invalid for primary',
            'bootstrap_unit': 'prompt; aligned old/new and shared U with all repeats remain together',
            'bootstrap_draws': 20000, 'seed': 20261109, 'rng': 'numpy.default_rng PCG64',
            'ci': 'percentile 95%, np.quantile default linear; no multiplicity adjustment for the one primary endpoint',
            'no_mean_absolute_substitution': True, 'all9_no_same_repeat_pair_deletion': True},
        'detection': {'statistic': 'Native gamma=0 edit-distance minimum over all256 cyclic shifts; evidence=-minimum; score>=threshold positive',
            'unit': 'mean of3 repeats within prompt', 'negative': 'design-specific M',
            'threshold': 'Minimum observed distinct M calibration prompt score with empirical FPR<=0.05; if no eligible score nextafter(max M,+infinity); ties not split.',
            'lock_before_test': True, 'all40_calibration_prompt_means_required': True,
            'eligibility': 'AUROC_new>=max(0.80,AUROC_old-0.02), TPR_new>=TPR_old-0.10; descriptive qualification only, no tau change; proceed test even if not eligible when matching passes',
            'test_metrics': ['AUROC', 'FPR', 'TPR', 'F1'],
            'no_common_negative_advantage_claim': True},
        'companion_metrics': ['W-U Delta J', 'M-U Delta J', 'W-M Delta J with independent M/M baseline',
            'prompt-conditioned NLL and W-U/M-U/W-M additive NLL contrasts', 'ROUGE-L F1',
            'token repeated4gram', 'token distinct4', 'output token/word length', 'support size distribution'],
        'nll': {'model': str(MODEL), 'same_model_as_generator': True, 'implementation': 'existing encode_nll_item and collate_nll_batch from quality_endpoint_attribution.py; teacher-forced scores',
            'rule': 'Prompt separately tokenized with BOS, decoded answer retokenized without added special/EOS tokens. Prompt labels and right padding=-100; causal shift; mean only answer targets. Max length2048; source prompt <=1792 and output<=256; unexpected truncation is a scoring failure. Online generation NLL retained only as diagnostic, not reported teacher-forced NLL.'},
        'rouge': 'existing vendored rouge_score 0.1.2, rougeL F1, Porter stemming; reference C4 natural continuation',
        'fourgrams': 'raw generated token IDs excluding terminal EOS; fraction duplicate occurrences and distinct fraction; undefined for fewer than4 tokens',
        'missing_rules': {'generation': 'Keep all planned IDs; log failures, rerun failed cells only; do not replace a valid adverse output. Block reconstruction compares existing tokens before writing missing cells.',
            'primary': 'Require all3 outputs for oldM,newM,U and nonempty word sets; if any missing, exclude prompt from BOTH old/new primary estimates; record reason, planned n160 and effective n. Empty output is retained but not scored as meaningful similarity. Single token with word content remains valid.',
            'detection': 'Fewer than2 retokenized tokens or nonfinite/failed detector invalidates that score only. Three M and three W scores needed per prompt/design; exclude both classes at that prompt for that design, not NLL/Jaccard.',
            'nll': 'At least1 scoreable answer token, nonempty decoded answer, finite NLL and no truncation; otherwise metric-specific missing. Three valid repeats per prompt/condition. Paired old/new changes require both sides.',
            'rouge': 'Empty text invalid, zero overlap otherwise valid0; 3 valid repeats for condition prompt mean.',
            'fourgram': 'Fewer than4 nonterminal-EOS tokens missing only for4gram metrics.',
            'calibration_detection_missing': 'Stop before test if40 complete M/W calibration means cannot be obtained; no sample replacement or threshold fit on test'},
        'stopping': 'No early efficacy stopping, no candidate/model/dataset additions. Resource shortages cause waiting or explicit incomplete report; never silently shrink design.',
        'implementation_audit_sha256': sha256(ROOT / 'audits/implementation.json'),
        'code_hashes': code_hashes(),
        'environment': {'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
                        'transformers': transformers.__version__, 'numpy': np.__version__}}
    save(ROOT / 'PROTOCOL_LOCKED.json', payload)
    (ROOT / 'PROTOCOL_LOCKED_ZH.md').write_text(
        '# E1 生成前锁定协议\n\n锁定 UTC：' + payload['created_utc'] + '\n\n'
        '这是2026-11-09新增计划，不追溯宣称历史预注册。完整机器规则见 `PROTOCOL_LOCKED.json`。\n\n'
        '## 固定设计\n200条新C4提示，源文件第201–400行；前40校准、后160测试；每提示3重复×5条件，共3000条，最多256新token。'
        '先完成600条校准并保存阈值，才生成2400条测试。tau始终0.90；不因资格或结果调整。\n\n'
        '## 共同生成与唯一变化\n温度1、全词表、无外层top-k/top-p截断、无重复惩罚、原样续写提示；BOS由tokenizer添加。'
        '全部条件首次EOS即停或达256；区别仅固定12候选与累计质量0.90支持。W/M同设计调用完全相同选择器。'
        '旧新M共享逐步新向量，U与M独立；旧新W共享密钥42及本区组偏移，跨区组无不可恢复状态。RNG实际种子见CSV。\n\n'
        '## 唯一主要终点\n每提示全部9个M/U对平均减3个无序U/U对平均；先跨提示均值，再取绝对值；R=|theta_old|-|theta_new|。'
        '160提示为独立单位，成对bootstrap20000次，种子20261109，百分位95%区间。W-M另用3个无序M/M对参照，不能用两项相减。\n\n'
        '## 检测与缺失\n原生最小编辑距离取负，分数>=阈值为阳性；每提示先平均3重复。各设计M作负类，'
        '选择校准经验FPR<=5%的最低观测分数；并列不拆分，无候选时nextafter(max,+inf)。校准资格失败仍按固定计划验证，不改tau。'
        '空输出保留但主终点无效；单token有词内容仍用于Jaccard；检测少于2token无效；NLL至少1个答案token；四元组少于4token仅该指标缺失。'
        '主要终点旧新共同删缺失提示，检测和各评分分别记录计划数/有效数，不跨指标自动删除。\n\n'
        '## 评分与范围\nNLL使用同一Llama-2评分，复用已有prompt-conditioned编码/掩码实现；排除提示和padding，不额外加入EOS，教师强制评分。'
        'ROUGE-L复用已有rouge_score，启用词干化；重复和多样性以排除末尾EOS的生成token四元组计算。伴随终点描述性报告。'
        '跨设置同时改变模型和任务，不是纯数据集效应；校准FPR不是测试保证；各设计AUROC负类不同，不作共同负类优势解释。\n\n'
        '## 审计与运行\n选择器共同输入、支持最小性、随机输入边际/非复用、原生检测器全偏移浮点等价审计已通过。'
        '临时接口检查5条×最多32token，单独保存，不混入正式预算。正式阶段只使用空闲GPU，不终止其他任务。'
        '完整代码、数据、模型哈希与失败/恢复规则均在JSON中锁定。\n')
    print('Protocol locked:', payload['created_utc'], sha256(ROOT / 'PROTOCOL_LOCKED.json'), flush=True)


if __name__ == '__main__':
    main()

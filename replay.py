"""Replay saved numerical data. No model, tokenizer, source text or GPU is used."""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, platform, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
TOL=1e-12

def load(rel): return json.loads((ROOT/rel).read_text(encoding='utf-8-sig'))
def rows(rel):
    with (ROOT/rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def snapshot():return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file()}
def check(a,b,label):
    if not (math.isfinite(float(a)) and math.isfinite(float(b))): raise ValueError(label+': nonfinite')
    error=abs(float(a)-float(b))
    if error>TOL:raise ValueError(f'{label}: {a!r} != {b!r}; error={error}')
    return error
def verify():
    entries={}
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected,name=line.split('  ',1);p=(ROOT/name).resolve()
        if ROOT not in p.parents or p.is_symlink() or not p.is_file():raise ValueError('Unsafe/missing member: '+name)
        if sha(p)!=expected:raise ValueError('Hash mismatch: '+name)
        entries[name]=expected
    actual=set(snapshot())-{'SHA256SUMS'}
    if actual!=set(entries):raise ValueError('Unlisted or missing package member')
    return len(entries)

def bootstrap_mean(x,rng,draws=20000):
    estimates=np.empty(draws)
    for first in range(0,draws,1000):
        n=min(1000,draws-first);ix=rng.integers(0,len(x),size=(n,len(x)))
        estimates[first:first+n]=x[ix].mean(axis=1)
    q=np.quantile(estimates,[.05,.95,.025,.975])
    return {'mean':float(x.mean()),'sd':float(x.std(ddof=1)),
        **dict(zip(('ci90_lower','ci90_upper','ci95_lower','ci95_upper'),map(float,q)))}

def bootstrap_reduction(old,new,rng,draws=20000,levels=(.025,.975)):
    estimates=np.empty(draws)
    for first in range(0,draws,1000):
        n=min(1000,draws-first);ix=rng.integers(0,len(old),size=(n,len(old)))
        estimates[first:first+n]=np.abs(old[ix].mean(axis=1))-np.abs(new[ix].mean(axis=1))
    lower,upper=np.quantile(estimates,levels)
    return {'estimate':abs(float(old.mean()))-abs(float(new.mean())),
        'ci_lower':float(lower),'ci_upper':float(upper),'old_abs_mean':abs(float(old.mean())),
        'new_abs_mean':abs(float(new.mean())),'n_prompts':len(old)}

def primary(output):
    # Execute the archived HQA inference code on unchanged calibration/effect CSVs.
    command=[sys.executable,'-X','utf8','-B',str(ROOT/'code/replay_hqa.py'),
        '--calibration-root',str(ROOT/'records/hqa/calibration_pareto'),
        '--validation-root',str(ROOT/'records/hqa/external_hqa/analysis'),
        '--output',str(output/'HQA_SELECTION_AND_PRIMARY.json')]
    call=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',check=False)
    (output/'hqa.stdout.log').write_text(call.stdout,encoding='utf-8')
    (output/'hqa.stderr.log').write_text(call.stderr,encoding='utf-8')
    if call.returncode:raise RuntimeError('HQA inference failed; inspect external logs')
    hqa=json.loads((output/'HQA_SELECTION_AND_PRIMARY.json').read_text(encoding='utf-8'))
    results=[]
    for alg in ('ExpEdit','PF'):
        r=hqa['primary_family']['results'][alg]
        results.append({'setting':alg+'/HQA','estimate':r['magnitude_reduction'],
            'ci_lower':r['bonferroni_ci97_5_lower'],'ci_upper':r['bonferroni_ci97_5_upper'],
            'interval':'97.5% Bonferroni simultaneous','n_prompts':r['n_prompts']})
    # PF/C4: retain the original endpoint order, including earlier RNG draws.
    effects=rows('records/pf_c4/prompt_effects.csv')
    order=load('data/pf_c4_analysis_order.json');rng=np.random.default_rng(order['seed'])
    arrays={};endpoint_results=[]
    for spec in order['endpoint_order']:
        subset=[r for r in effects if r['design']==spec['design']]
        if len(subset)!=160 or len({r['sample_id'] for r in subset})!=160:raise ValueError('PF/C4 sample pairing')
        name=spec['endpoint']+'__'+spec['contrast'];x=np.asarray([float(r[name]) for r in subset])
        arrays[(spec['design'],spec['endpoint'],spec['contrast'])]=x
        endpoint_results.append(dict(spec,**bootstrap_mean(x,rng,order['bootstrap_draws'])))
    pf=[]
    for spec in order['target_reductions']:
        r=bootstrap_reduction(arrays[('baseline','nll','m_minus_u')],arrays[(spec['design'],'nll','m_minus_u')],rng)
        for k,key in [('estimate','magnitude_reduction'),('ci_lower','ci95_lower'),('ci_upper','ci95_upper')]:check(r[k],spec[key],'PF/C4 '+k)
        pf.append(dict(r,setting='PF/C4',interval='95% single endpoint'))
    if len(pf)!=1:raise ValueError('Expected one prespecified PF/C4 selected design')
    results+=pf
    save(output/'PF_C4_ENDPOINTS.json',endpoint_results)
    # ExpEdit/C4: keep its original 159 complete pairs and original RNG array.
    exp_rows=rows('records/expedit_c4/analysis/test/prompt_statistics.csv')
    paired=[r for r in exp_rows if r['old_mu_delta_j'] not in ('','None') and r['new_mu_delta_j'] not in ('','None')]
    values=np.asarray([[float(r['old_mu_delta_j']),float(r['new_mu_delta_j'])] for r in paired])
    ix=np.random.default_rng(20261109).integers(0,len(values),(20000,len(values)))
    means=values[ix].mean(axis=1);dist=np.abs(means[:,0])-np.abs(means[:,1])
    lower,upper=np.quantile(dist,[.025,.975]);old,new=values.mean(axis=0)
    results.append({'setting':'ExpEdit/C4','estimate':float(abs(old)-abs(new)),
        'ci_lower':float(lower),'ci_upper':float(upper),'n_prompts':len(values),'interval':'95% single endpoint'})
    expected=load('expected/MAIN_RESULTS.json')
    refs={r['analysis']:tuple(r[k] for k in ('estimate','ci_lower','ci_upper')) for r in expected}
    errors=[]
    for r in results:
        for k,v in zip(('estimate','ci_lower','ci_upper'),refs[r['setting']]):errors.append(check(r[k],v,r['setting']+'/'+k))
    if [r['n_prompts'] for r in results]!=[160,160,160,159]:raise ValueError('Primary sample counts')
    save(output/'TABLE2.json',{'rows':results,'max_absolute_error':max(errors),'tolerance':TOL})
    with (output/'TABLE2.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['setting','estimate','ci_lower','ci_upper','interval','n_prompts']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(results)
    return {'primary_results':4,'maximum_absolute_error':max(errors),'scope':'Recomputed from saved prompt-level metrics; no source-text/tokenizer reconstruction or model rescoring.'}

def auroc(m,w):
    # Pairwise concordance with half weight for ties is the empirical AUROC.
    a=np.asarray(w)[:,None]-np.asarray(m)[None,:]
    return float((np.sum(a>0)+.5*np.sum(a==0))/(len(m)*len(w)))

def detection(output):
    command=[sys.executable,'-X','utf8','-B',str(ROOT/'extras/s21/replay_s21.py'),'--output',str(output/'S21_summary_reassembly')]
    r=subprocess.run(command,capture_output=True,text=True,encoding='utf-8')
    (output/'s21.stdout.log').write_text(r.stdout,encoding='utf-8')
    (output/'s21.stderr.log').write_text(r.stderr,encoding='utf-8')
    if r.returncode:raise RuntimeError('S21 saved-summary reassembly failed')
    refs=json.loads((output/'S21_summary_reassembly/AUDIT.json').read_text(encoding='utf-8'))['rows']
    data=load('data/detection_response_scores.json');grouped=defaultdict(list)
    for row in data:
        if row['stage']!='test':continue
        grouped[(row['setting'],row['version'],row['class'],row['sample_id'])].append(row)
    actual=[];errors=[]
    for ref in refs:
        setting,version=ref['setting'],ref['version'];scores={}
        for (s,v,label,sample),records in grouped.items():
            if (s,v)!=(setting,version):continue
            if len(records)!=3 or {r['repeat'] for r in records}!={0,1,2}:raise ValueError('Repeated-score identity mismatch')
            if all(r['status']=='ok' and r['score'] is not None and math.isfinite(r['score']) for r in records):
                scores[(label,sample)]=float(np.mean([r['score'] for r in sorted(records,key=lambda r:r['repeat'])]))
        common=sorted({i for c,i in scores if c=='M'}&{i for c,i in scores if c=='W'})
        m=np.asarray([scores[('M',i)] for i in common]);w=np.asarray([scores[('W',i)] for i in common])
        threshold=ref['threshold'];fp=int((m>=threshold).sum());tp=int((w>=threshold).sum())
        result=dict(setting=setting,version=version,threshold=threshold,auroc=auroc(m,w),
            fp=fp,tp=tp,n_m=len(m),n_w=len(w),fpr=fp/len(m),tpr=tp/len(w))
        for k in ('fp','tp','n_m','n_w'):
            if result[k]!=ref[k]:raise ValueError(f'Detection count mismatch {setting}/{version}/{k}: {result[k]} != {ref[k]}')
        for k in ('auroc','fpr','tpr'):errors.append(check(result[k],ref[k],setting+'/'+version+'/'+k))
        actual.append(result)
    save(output/'S21_INDEPENDENT_FROM_SCORES.json',{'rows':actual,'max_absolute_error':max(errors),
        'scope':'Reaggregate three saved response scores per prompt, intersect complete M/W prompt sets within version, then use frozen calibration thresholds. No detector is run.'})
    return {'rows':len(actual),'maximum_absolute_error':max(errors),'prompt_score_reaggregation':True}

def timing(output):
    records=load('data/timing_records.json');ids=load('data/timing_prompt_ids.json')
    if len(records)!=240 or len(ids)!=20:raise ValueError('Timing sample size')
    for row in records:
        if row['status']!='ok' or row['failure_or_exclusion'] is not None:raise ValueError('Timing exclusion')
        if row['generated_token_count_including_eos']-int(row['stopped_by_eos'])!=row['generated_tokens_excluding_terminal_eos']:raise ValueError('Timing EOS count')
        check(row['tokens_per_second'],row['generated_tokens_excluding_terminal_eos']/row['elapsed_seconds'],'timing token/s')
    draws=np.random.default_rng(42).integers(0,len(ids),(20000,len(ids)))
    def summarize(order=None):
        values=[]
        for sample in ids:
            group=[]
            for version in ('old','new'):
                items=[r for r in records if r['sample_id']==sample and r['version']==version and (order is None or r['pair_order']==order)]
                if len(items)!=(6 if order is None else 3):raise ValueError('Timing pairing')
                group.append(float(np.mean([r['tokens_per_second'] for r in items])))
            values.append(group)
        values=np.asarray(values);old,new=values.mean(axis=0);bs=values[draws].mean(axis=1)
        distributions=np.column_stack((bs,bs[:,1]-bs[:,0],100*(bs[:,1]/bs[:,0]-1)))
        points=[old,new,new-old,100*(new/old-1)]
        return {key:{'estimate':float(point),'ci95_percentile':np.percentile(distributions[:,i],[2.5,97.5]).tolist()}
            for i,(key,point) in enumerate(zip(('old_tokens_per_second','new_tokens_per_second','difference_tokens_per_second','relative_percent'),points))}
    result={'primary':summarize(),'execution_order':{order:summarize(order) for order in ('old_then_new','new_then_old')}}
    ref=load('expected/EXPEDIT_C4_TIMING.json');errors=[]
    def compare(actual,expected,path=''):
        for k,v in actual.items():
            if isinstance(v,dict):compare(v,expected[k],path+'/'+k)
            elif isinstance(v,list):errors.extend(check(a,b,path+'/'+k) for a,b in zip(v,expected[k]))
            else:errors.append(check(v,expected[k],path+'/'+k))
    compare(result,ref)
    save(output/'EXPEDIT_C4_TIMING.json',result)
    return {'records':240,'independent_prompts':20,'maximum_absolute_error':max(errors),
        'scope':'Statistics from existing durations and token counts. Sequence-equivalence/GPU-monitoring assertions are historical, not rerun by this package.'}

def pairing_and_archived_audits(output):
    data=rows('records/delta_j_pairing/per_prompt_comparison.csv')
    if len(data)!=160:raise ValueError('Delta J prompt count')
    a=[];b=[];errors=[]
    for r in data:
        js=[float(r[f'J_W_U_run{i}']) for i in range(5)]
        baseline=float(r['UU_A_ten_pairs']);other=float(r['UU_B_ten_pairs'])
        errors.append(check(baseline,other,'shared U/U'))
        av=js[0]-baseline;bv=float(np.mean(js))-other
        for actual,key in [(av,'Delta_A_recomputed'),(av,'Delta_A_saved'),(bv,'Delta_B_recomputed'),(bv,'Delta_B_saved')]:errors.append(check(actual,float(r[key]),key))
        a.append(av);b.append(bv)
    check(np.mean(a),.010571009913404142,'single U mean');check(np.mean(b),.013104019555177798,'five U mean')
    save(output/'DELTA_J_PAIRING.json',{'n':len(data),'single_U_mean':float(np.mean(a)),
        'five_U_mean':float(np.mean(b)),'difference':float(np.mean(b)-np.mean(a)),
        'maximum_absolute_error':max(errors),'scope':'Saved pairwise similarities, not Jaccard recomputation from source text; shared records are not independent replications.'})
    noops=load('data/noop_pair_checks.json');audit={}
    for alg,value in noops.items():
        rr=value['pairs'];actual={'rows':len(rr),'ok_pairs':sum(r['status']=='ok' for r in rr),
            'token_exact_pairs':sum(bool(r['token_ids_exact']) for r in rr),
            'text_exact_pairs':sum(bool(r['decoded_text_exact']) for r in rr),
            'processor_exact_pairs':sum(bool(r['processor']['returned_logits_exact_all_steps']) for r in rr),
            'total_processor_calls':sum(r['processor']['calls'] or 0 for r in rr),
            'dipmark_counterfactual_changed_pairs':sum((r['processor']['counterfactual_changed_calls'] or 0)>0 for r in rr)}
        if actual!=value['summary']:raise ValueError('No-op archived count mismatch: '+alg)
        audit[alg]=actual
    save(output/'TABLE1_ARCHIVED_COUNT_RECHECK.json',{'records':audit,
        'scope':'Recounts saved boolean audit records. No new model execution, token/text equality comparison, trajectory audit or random-input function rerun is claimed. Full six-implementation historical table is in expected/TABLE1_ARCHIVED.json.'})
    r=subprocess.run([sys.executable,'-X','utf8','-B',str(ROOT/'extras/s28a/replay_summary.py')],capture_output=True,text=True,encoding='utf-8')
    if r.returncode:raise RuntimeError('S28a arithmetic replay failed: '+r.stderr)
    (output/'S28a.json').write_text(r.stdout,encoding='utf-8')
    return {'pairing_prompt_count':160,'noop_archive_algorithms_recounted':3,'S28a_arithmetic_replay':True}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='A new directory outside this package; never overwritten')
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    count=verify()
    if args.verify_only:
        print(json.dumps({'status':'PASS','manifest_entries':count}));return
    if args.output is None:parser.error('--output is required unless --verify-only')
    output=args.output.resolve()
    if output.exists() or output==ROOT or ROOT in output.parents or output in ROOT.parents:parser.error('Choose a new output directory outside the package')
    before=snapshot();output.mkdir(parents=True)
    report={'status':'RUNNING','python':platform.python_version(),'numpy':np.__version__,
        'manifest_entries':count,'models_loaded':False,'source_text_reconstructed':False,
        'scope':'Numeric statistical replay; narrower than the full internal server archive.'}
    try:
        report['primary']=primary(output);report['detection']=detection(output)
        report['timing']=timing(output);report['other']=pairing_and_archived_audits(output)
        report['source_unchanged']=before==snapshot()
        if not report['source_unchanged']:raise RuntimeError('Source package was modified')
        report['status']='PASS'
    except Exception as error:
        report['status']='FAIL';report['error']=type(error).__name__+': '+str(error)
        save(output/'ACCEPTANCE.json',report)
        print(json.dumps(report,ensure_ascii=False,indent=2));raise
    save(output/'ACCEPTANCE.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

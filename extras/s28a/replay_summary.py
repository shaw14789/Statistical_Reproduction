"""Replay the exploratory two-row table from saved paired prompt contrasts."""
from pathlib import Path
from decimal import Decimal,localcontext
import csv,json,hashlib
root=Path(__file__).resolve().parent
expected=json.loads((root/'summary.json').read_text(encoding='utf-8'))
data=root/'prompt_pairs.csv'
assert hashlib.sha256(data.read_bytes()).hexdigest()==expected['input_pairs_sha256']
with data.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
result={}
with localcontext() as ctx:
    ctx.prec=50
    for setting,ref in expected['results'].items():
        group=[r for r in rows if r['setting']==setting]
        assert len({r['sample_id'] for r in group})==len(group)==ref['n']
        a=[Decimal(r['old_d']) for r in group];b=[Decimal(r['new_d']) for r in group]
        mean=lambda xs:sum(xs,Decimal(0))/Decimal(len(group))
        actual={'n':len(group),'mean_absolute_old':str(mean([abs(v) for v in a])),'mean_absolute_new':str(mean([abs(v) for v in b])),'absolute_smaller_count':sum(abs(y)<abs(x) for x,y in zip(a,b)),'absolute_equal_count':sum(abs(y)==abs(x) for x,y in zip(a,b)),'absolute_greater_count':sum(abs(y)>abs(x) for x,y in zip(a,b)),'signed_mean_old':str(mean(a)),'signed_mean_new':str(mean(b)),'primary_recovery':str(abs(mean(a))-abs(mean(b)))}
        assert actual==ref,(setting,actual,ref)
        result[setting]=actual
print(json.dumps({'status':'PASS','results':result,'scope':'saved-pair exploratory summaries only; no new confidence intervals or tests'},ensure_ascii=False,indent=2))

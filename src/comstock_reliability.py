"""External exploratory risk-retention evaluation; frozen ComStock daily residuals."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.comstock_portfolio import read_shards
from src.paired_risk import MODELS
from src.seasonal_calibration import distributions
from src.reliability_screen import evaluate

def windows(g,year):
    p=g.pivot(index='day',columns=['building_id','model'],values='residual')
    p.index=pd.to_datetime(p.index);p=p.reindex(pd.date_range(f'{year}-01-01',f'{year}-12-31'))
    s=g.groupby('building_id').scale.agg(['min','max'])
    if not np.allclose(s['min'],s['max']):raise ValueError('Inconsistent training scales')
    bs=sorted(b for b in set(p.columns.get_level_values(0)) if all((b,m) in p.columns for m in MODELS) and s.loc[b,'min']>0)
    if len(bs)<2:return []
    rng=np.random.default_rng(42);out=[]
    for n in [2,5,10,20]:
        if n>len(bs):continue
        subs={tuple(sorted(rng.choice(bs,n,replace=False))) for _ in range(10 if n<len(bs) else 1)}
        for sub in sorted(subs):
            x=np.stack([p.loc[:,[(b,m) for b in sub]].to_numpy(float) for m in MODELS])/s.loc[list(sub),'min'].to_numpy()
            x[:,~np.isfinite(x).all(axis=(0,2)),:]=np.nan
            for start in range(181,len(p)-29,30):
                if not np.isfinite(x[:,start:start+30,:]).all():continue
                sims=[distributions(y[:start],7,1000,42) for y in x]
                # Match the BDG2 v4.3 support gate, even though only U2 is evaluated.
                if any('U3_recent90' not in z or 'U2_synchronous' not in z for z in sims):continue
                for m,y,z in zip(MODELS,x,sims):
                    lo,hi=np.quantile(z['U2_synchronous'],[.05,.95])
                    out.append(dict(subset=';'.join(map(str,sub)),model=m,n=n,start=start,level=.9,block=7,method='U2_synchronous',lo=lo/n,hi=hi/n,width=(hi-lo)/n,error=y[start:start+30].sum()/n))
    return out

def composition_check(f):
    f=f.copy();f['risk']=np.maximum(abs(f.lo),abs(f.hi))/30;f['actual_abs']=abs(f.error)/30
    rows=[]
    for (model,n),g in f.groupby(['model','n']):
        for threshold in [.02,.05,.10]:
            for mult in [.5,1.,2.,np.inf]:
                z=g.assign(accepted=g.risk<=threshold*mult,bad=g.actual_abs>threshold)
                z['accepted_bad']=z.bad.where(z.accepted)
                z['false_accept']=z.accepted&z.bad
                s=z.groupby('site_id').agg(retention=('accepted','mean'),baseline=('bad','mean'),accepted_bad=('accepted_bad','mean'))
                a=s[s.retention>0]
                rows.append(dict(model=model,n=n,threshold=threshold,multiplier=mult,sites=len(s),accepted_sites=len(a),retention=s.retention.mean(),baseline_same_sites=a.baseline.mean(),accepted_bad=a.accepted_bad.mean(),delta_same_sites=(a.accepted_bad-a.baseline).mean(),pooled_retention=z.accepted.mean(),pooled_baseline=z.bad.mean(),pooled_accepted_bad=z.loc[z.accepted,'bad'].mean(),pooled_false_accept=z.false_accept.mean()))
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=read_shards(d/'comstock','five_model_daily_residuals.csv.gz')
    if f.duplicated(['building_id','policy','train_year','test_year','model','day']).any():raise ValueError('Duplicate daily keys')
    rows=[]
    for (policy,tr,te,county),g in f.groupby(['policy','train_year','test_year','county']):
        for row in windows(g,te):rows.append(dict(policy=policy,train_year=tr,test_year=te,site_id=county,**row))
    z=pd.DataFrame(rows)
    if z.empty:raise ValueError('No supported ComStock windows')
    z.to_csv(o/'comstock_windows.csv.gz',index=False,compression='gzip')
    summaries=[];checks=[]
    for (policy,tr,te),g in z.groupby(['policy','train_year','test_year']):
        summaries.append(evaluate(g).assign(policy=policy,train_year=tr,test_year=te))
        checks.append(composition_check(g).assign(dataset='ComStock',policy=policy,train_year=tr,test_year=te))
    b=pd.read_csv(d/'bdg2'/'rolling_windows.csv')
    b=b[(b.level==.9)&(b.block==7)&(b.method=='U2_synchronous')]
    checks.append(composition_check(b).assign(dataset='BDG2',policy='observed',train_year=2016,test_year=2017))
    s=pd.concat(summaries,ignore_index=True);s.to_csv(o/'comstock_reliability.csv',index=False)
    c=pd.concat(checks,ignore_index=True);c.to_csv(o/'composition_sensitivity.csv',index=False)
    print(c[(c.n==5)&(c.threshold==.05)&(c.multiplier==1)].to_string(index=False))
    print(json.dumps(dict(windows=len(z),counties=z.site_id.nunique(),buildings=f.building_id.nunique(),summary_rows=len(s),composition_rows=len(c),note='Frozen exploratory thresholds; prior reporting residuals required, not prospective retrofit certification. Site composition and pooled window sensitivities; overlapping portfolios not independent.')))
if __name__=='__main__':main()

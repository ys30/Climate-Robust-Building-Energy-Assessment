"""Forward rolling 30-day pseudo-report intervals with matched five-model panels."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.paired_risk import MODELS

def distributions(a,block,draws=1000,seed=42):
    good=np.isfinite(a).all(axis=1)
    starts=np.array([i for i in range(len(a)-block+1) if good[i:i+block].all()])
    if len(starts)<30:return {}
    rng=np.random.default_rng(seed);n=a.shape[1];h=30;k=(h+block-1)//block
    mu=a[good].mean(axis=0);sd=np.sqrt(h*np.var(a[good],axis=0,ddof=1).sum())
    out={'U0_iid':rng.normal(h*mu.sum(),sd,draws)}
    for sync,name in [(False,'U1_independent'),(True,'U2_synchronous')]:
        ix=rng.choice(starts,size=(draws,k,1 if sync else n))
        ix=(ix[:,:,None,:]+np.arange(block)[None,None,:,None]).reshape(draws,k*block,-1)[:,:h]
        out[name]=a[ix,np.arange(n)].sum(axis=(1,2))
    # Recent-history conditioning: use only blocks wholly inside previous 90 days.
    recent=starts[starts>=len(a)-90]
    if len(recent)>=30:
        ix=rng.choice(recent,size=(draws,k,1))
        ix=(ix[:,:,None,:]+np.arange(block)[None,None,:,None]).reshape(draws,k*block,-1)[:,:h]
        out['U3_recent90']=a[ix,np.arange(n)].sum(axis=(1,2))
    return out

def evaluate(x,block=7,draws=1000):
    # x: model x day x building; require same validity across models.
    x=x.copy();x[:,~np.isfinite(x).all(axis=(0,2)),:]=np.nan
    rows=[]
    for start in range(181,365-29,30):
        if not np.isfinite(x[:,start:start+30,:]).all():continue
        sims=[distributions(y[:start],block,draws) for y in x]
        methods=set.intersection(*(set(s) for s in sims))
        if 'U3_recent90' not in methods:continue # paired support for all methods
        for m,y,s in zip(MODELS,x,sims):
            actual=y[start:start+30].sum();n=y.shape[1]
            for method in sorted(methods):
                for level in [.9,.95]:
                    lo,hi=np.quantile(s[method],[(1-level)/2,(1+level)/2])
                    alpha=1-level
                    score=(hi-lo)+2/alpha*(max(lo-actual,0)+max(actual-hi,0))
                    rows.append(dict(model=m,method=method,level=level,block=block,start=start,n=n,covered=int(lo<=actual<=hi),width=(hi-lo)/n,interval_score=score/n,false_positive=int(actual>hi),error=actual/n,lo=lo/n,hi=hi/n))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(d/'hourly_residuals.csv.gz',usecols=['timestamp','building_id','site_id','model','residual'])
    f['day']=pd.to_datetime(f.timestamp).dt.normalize()
    q=f.groupby(['site_id','building_id','model','day']).residual.agg(['sum','count']).reset_index()
    q['e']=q['sum'].where(q['count'].eq(24))
    scales=pd.read_csv(d/'training_scales.csv').set_index('building_id').scale
    rng=np.random.default_rng(42);rows=[]
    for site,g in q.groupby('site_id'):
        p=g.pivot(index='day',columns=['building_id','model'],values='e').reindex(pd.date_range('2017-01-01','2017-12-31'))
        bs=sorted(set(p.columns.get_level_values(0)))
        for n in [2,5,10,20]:
            if len(bs)<n:continue
            subsets={tuple(sorted(rng.choice(bs,n,replace=False))) for _ in range(10 if n<len(bs) else 1)}
            for sub in sorted(subsets):
                x=np.stack([p.loc[:,[(b,m) for b in sub]].to_numpy(float) for m in MODELS])/scales.reindex(sub).to_numpy()
                for block in [7,14]:
                    for row in evaluate(x,block):rows.append(dict(site_id=site,subset=';'.join(sub),**row))
    f=pd.DataFrame(rows)
    if f.empty:raise ValueError('No paired supported windows')
    f.to_csv(o/'rolling_windows.csv',index=False)
    keys=['model','method','level','block','n']
    metrics=['covered','width','interval_score','false_positive']
    site=f.groupby(keys+['site_id'])[metrics].mean().reset_index()
    site.to_csv(o/'rolling_sites.csv',index=False)
    summary=site.groupby(keys).agg(sites=('site_id','nunique'),**{m:(m,'mean') for m in metrics}).reset_index()
    summary.to_csv(o/'rolling_summary.csv',index=False)
    print(summary.query('level==0.9 and block==7 and n==5').to_string(index=False))
    print(json.dumps(dict(records=len(f),sites=int(f.site_id.nunique()),note='Rolling prior-only recent-history proxy, not same-season multi-year calibration; matched U3 support; overlapping portfolios; pseudo-null not verified untreated buildings.')))
if __name__=='__main__':main()

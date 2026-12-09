"""Baseline-only interval comparison, fixed frozen report windows.
U4 uses in-sample fit; B0/B1/B2 use purged quarter crossfit, both 2016 only.
No report residual enters interval estimation. Report availability remains retrospective.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from src.seasonal_calibration import distributions

def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    f=pd.read_csv(d/'cv/baseline_cv_daily.csv.gz')
    f['day']=pd.to_datetime(f.day)
    assert not f.duplicated(['building_id','model','day']).any()
    scales=pd.read_csv(d/'frozen/training_scales.csv').set_index('building_id').scale
    u=pd.read_csv(d/'fsu/fsu_windows.csv')
    keys=['site_id','subset','model','level','block','start','n']
    assert not u.duplicated(keys).any()
    models=sorted(u.model.unique())
    p=f.pivot(index='day',columns=['building_id','model'],values='residual').reindex(pd.date_range('2016-01-01','2016-12-31'))
    rows=[];excluded=[];support=[]
    # Identical baseline day mask across M0/M1 and all buildings in each subset.
    for (site,sub,block,n),g in u.groupby(['site_id','subset','block','n']):
        bs=sub.split(';')
        assert len(bs)==n
        x=np.stack([p.loc[:,[(b,m) for b in bs]].to_numpy(float) for m in models])/scales.reindex(bs).to_numpy()
        valid=np.isfinite(x).all(axis=(0,2));x[:,~valid,:]=np.nan
        # Prevent simulated blocks crossing held-out quarter boundaries:
        # crossfit prediction model changes at each boundary.
        for boundary in ['2016-04-01','2016-07-01','2016-10-01']:
            x[:,p.index.get_loc(pd.Timestamp(boundary)),:]=np.nan
        sims={m:distributions(y,int(block),draws=2000,seed=42) for m,y in zip(models,x)}
        methods=['U0_iid','U1_independent','U2_synchronous']
        ok=all(all(a in s for a in methods) for s in sims.values())
        support.append(dict(site_id=site,subset=sub,block=block,n=n,baseline_days=int(np.isfinite(x).all(axis=(0,2)).sum()),supported=ok))
        if not ok:
            excluded.extend(g[keys].to_dict('records'));continue
        for a in g.to_dict('records'):
            base={k:a[k] for k in keys};y=a['error'];level=a['level']
            rows.append({**base,**{k:a[k] for k in ['method','error','lo','hi','covered','width','interval_score']}})
            for name in methods:
                lo,hi=np.quantile(sims[a['model']][name],[(1-level)/2,(1+level)/2])/n
                score=hi-lo+2/(1-level)*(max(lo-y,0)+max(y-hi,0))
                rows.append(dict(**base,method='B'+name[1:],error=y,lo=lo,hi=hi,covered=int(lo<=y<=hi),width=hi-lo,interval_score=score))
    pd.DataFrame(support).to_csv(o/'baseline_support.csv',index=False)
    pd.DataFrame(excluded,columns=keys).to_csv(o/'excluded_windows.csv',index=False)
    z=pd.DataFrame(rows)
    if z.empty:raise RuntimeError('No common baseline-only intervals')
    assert z.groupby(keys).method.nunique().eq(4).all()
    z['lower_penalty']=2/(1-z.level)*np.maximum(z.lo-z.error,0)
    z['upper_penalty']=2/(1-z.level)*np.maximum(z.error-z.hi,0)
    assert np.allclose(z.interval_score,z.width+z.lower_penalty+z.upper_penalty)
    z.to_csv(o/'baseline_interval_windows.csv.gz',index=False)
    k=['model','level','block','n','method'];v=['covered','width','interval_score','lower_penalty','upper_penalty']
    site=z.groupby(k+['site_id'])[v].mean().reset_index()
    site.to_csv(o/'baseline_interval_sites.csv',index=False)
    s=site.groupby(k).agg(sites=('site_id','nunique'),**{m:(m,'mean') for m in v}).reset_index()
    s=s.merge(z.groupby(k).size().rename('records').reset_index(),on=k)
    s.to_csv(o/'baseline_interval_summary.csv',index=False)
    w=z.pivot(index=keys,columns='method',values=v)
    out=[]
    for name in ['B0_iid','B1_independent','B2_synchronous']:
        q=(w.xs(name,axis=1,level=1)-w.xs('U4_BPA_RSS',axis=1,level=1)).reset_index()
        kk=['model','level','block','n']
        q=q.groupby(kk+['site_id'])[v].mean().reset_index().groupby(kk)[v].mean().reset_index()
        q['contrast']=name+'_minus_U4';out.append(q)
    pd.concat(out).to_csv(o/'baseline_interval_contrasts.csv',index=False)
    print(s.query('level==0.9 and block==7 and n==5').to_string(index=False))
    print('Matched windows',len(z)//4,'excluded',len(excluded),'records',len(z))
if __name__=='__main__':main()

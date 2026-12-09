"""Date-block bootstrap of within/between site-pair dependence contrasts.
Conditional on observed buildings/sites; not population-level site inference.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from src.paired_risk import MODELS
def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    f=pd.read_csv(d/'bdg2/hourly_residuals.csv.gz',usecols=['timestamp','building_id','site_id','model','residual'])
    f['day']=pd.to_datetime(f.timestamp).dt.normalize()
    f.residual=f.residual.where(np.isfinite(f.residual))
    q=f.groupby(['day','building_id','model']).residual.agg(['sum','count']).reset_index()
    q['e']=q['sum'].where(q['count'].eq(24))
    site=f[['building_id','site_id']].drop_duplicates().set_index('building_id').site_id
    assert site.index.is_unique
    b=sorted(site.index);ss=site.reindex(b).to_numpy()
    wg=pd.read_csv(d/'weather/weather_groups.csv').set_index('site_id').weather_series_sha256.reindex(ss).to_numpy()
    assert pd.notna(wg).all()
    p=q.pivot(index='day',columns=['building_id','model'],values='e').reindex(pd.date_range('2017-01-01','2017-12-31'))
    x=np.stack([p.loc[:,[(i,m) for i in b]].to_numpy(float) for m in MODELS])
    # Fix pair eligibility across models before resampling.
    ok=np.isfinite(x).all(axis=0).astype(float)
    i,j=np.triu_indices(len(b),1)
    keep=(ok.T@ok)[i,j]>=180
    i=i[keep];j=j[keep]
    typ=np.where(ss[i]==ss[j],'within',np.where(wg[i]==wg[j],'shared_weather','distinct_weather'))
    labels=np.array([';'.join(sorted((a,c))) for a,c in zip(ss[i],ss[j])])
    keys=sorted(set(zip(typ,labels)))
    masks=[np.flatnonzero((typ==t)&(labels==l)) for t,l in keys]
    def correlations(a):
        # Pairwise-complete Pearson, using matrix products on pair-specific support.
        valid=np.isfinite(a).astype(float);z=np.nan_to_num(a,nan=0.)
        count=valid.T@valid
        s=z.T@valid;ssq=(z*z).T@valid;cross=z.T@z
        with np.errstate(divide='ignore',invalid='ignore'):
            cov=cross-s*s.T/count
            var=ssq-s*s/count
            rho=cov/np.sqrt(np.maximum(var,0)*np.maximum(var.T,0))
        out=rho[i,j];out[(count[i,j]<90)|~np.isfinite(out)]=np.nan
        return np.clip(out,-1,1)
    def summarize(a):
        v=correlations(a)
        med=np.array([np.nanmedian(v[k]) if np.isfinite(v[k]).any() else np.nan for k in masks])
        kinds=np.array([t for t,l in keys])
        w=np.nanmedian(med[kinds=='within']);c=np.nanmedian(med[kinds=='distinct_weather'])
        return w,c,w-c,med
    rng=np.random.default_rng(20261209);rows=[];strata=[]
    for k,m in enumerate(MODELS):
        w,c,delta,med=summarize(x[k])
        for (t,l),v,mask in zip(keys,med,masks):strata.append(dict(model=m,kind=t,site_pair=l,pairs=len(mask),median_rho=v))
        for block in [7,14,30]:
            vals=[]
            for _ in range(300):
                # Synchronous circular blocks preserve cross-building shocks.
                starts=rng.integers(0,365,size=int(np.ceil(365/block)))
                ix=((starts[:,None]+np.arange(block))%365).ravel()[:365]
                vals.append(summarize(x[k,ix])[2])
            lo,hi=np.nanquantile(vals,[.025,.975])
            rows.append(dict(model=m,block=block,draws=len(vals),within=w,between_distinct=c,contrast=delta,lo=lo,hi=hi,pairs=len(i),within_strata=sum(t=='within' for t,l in keys),between_strata=sum(t=='distinct_weather' for t,l in keys)))
    pd.DataFrame(strata).to_csv(o/'pair_strata.csv',index=False)
    s=pd.DataFrame(rows);s.to_csv(o/'date_block_contrasts.csv',index=False);print(s.to_string(index=False))
    print('Conditional date-resampling intervals only; fixed site cohort, local dates, no independent pair inference.')
if __name__=='__main__':main()

"""v6.3 BDG2 cross-site dependence on matched five-model local-date residuals."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.paired_risk import MODELS

def stats(x):
    c=np.cov(x,rowvar=False,ddof=1);v=np.diag(c)
    if not np.isfinite(c).all() or (v<=0).any():return None
    s=np.sqrt(v);i,j=np.triu_indices(len(v),1);rho=c[i,j]/(s[i]*s[j])
    ind=v.sum();joint=c.sum();vif=joint/ind
    return dict(vif=vif,rho_mean=rho.mean(),rho_weighted=c[i,j].sum()/(s[i]*s[j]).sum(),rho_p10=np.quantile(rho,.1),rho_p90=np.quantile(rho,.9),joint_variance=joint,independent_variance=ind,sd_ratio=np.sqrt(max(vif,0)),n_eff_reference=len(v)/vif if vif>0 else np.nan,identity_error=abs(vif-1-2*c[i,j].sum()/ind))

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(d/'bdg2/hourly_residuals.csv.gz',usecols=['timestamp','building_id','site_id','model','residual'])
    f.timestamp=pd.to_datetime(f.timestamp);f['day']=f.timestamp.dt.normalize()
    assert not f.duplicated(['timestamp','building_id','model']).any()
    f.residual=f.residual.where(np.isfinite(f.residual))
    q=f.groupby(['site_id','building_id','model','day']).residual.agg(['sum','count']).reset_index()
    q['residual']=q['sum'].where(q['count'].eq(24))
    site=f[['building_id','site_id']].drop_duplicates().set_index('building_id').site_id
    assert site.index.is_unique
    sc=pd.read_csv(d/'bdg2/training_scales.csv').set_index('building_id').scale
    wg=pd.read_csv(d/'weather/weather_groups.csv').set_index('site_id').weather_series_sha256
    b=sorted(site.index);dates=pd.date_range('2017-01-01','2017-12-31')
    panel=q.pivot(index='day',columns=['building_id','model'],values='residual').reindex(dates)
    assert all((i,m) in panel.columns for i in b for m in MODELS)
    assert np.isfinite(sc.reindex(b)).all() and sc.reindex(b).gt(0).all()
    assert wg.reindex(site.unique()).notna().all()
    x=np.stack([panel.loc[:,[(i,m) for i in b]].to_numpy(float) for m in MODELS])
    sites=site.reindex(b).to_numpy();groups=wg.reindex(sites).to_numpy();scale=sc.reindex(b).to_numpy()
    rows=[];coverage=[]
    rng=np.random.default_rng(20261209)
    def evaluate(ix,design):
        ix=np.array(sorted(ix));z=x[:,:,ix]
        valid=np.isfinite(z).all(axis=(0,2))
        if valid.sum()<180:return
        ss=sites[ix];gg=groups[ix]
        label=';'.join(b[i] for i in ix)
        stratum=';'.join(sorted(set(ss)))
        for h in [1,7,30,60,90]:
            starts=[i for i in range(0,len(dates)-h+1,h) if valid[i:i+h].all()]
            if len(starts)<4:continue
            blocks=np.stack([z[:,i:i+h,:].sum(axis=1) for i in starts],axis=1)
            for weight,w,den in [('raw',np.ones(len(ix)),scale[ix].sum()),('normalized',1/scale[ix],len(ix))]:
                for k,m in enumerate(MODELS):
                    v=stats(blocks[k]*w)
                    if v is None:continue
                    rows.append(dict(design=design,subset=label,site_set=stratum,sites=len(set(ss)),weather_groups=len(set(gg)),n=len(ix),model=m,weighting=weight,horizon=h,windows=len(starts),days=int(valid.sum()),portfolio_sd=np.sqrt(max(v['joint_variance'],0))/den,independent_sd=np.sqrt(v['independent_variance'])/den,**v))
    # Exhaustive building pairs, matched model support. Site-pair strata retained.
    for i,j in itertools.combinations(range(len(b)),2):
        typ='within_site' if sites[i]==sites[j] else ('between_shared_weather' if groups[i]==groups[j] else 'between_distinct_weather')
        evaluate((i,j),typ)
    # Unique subsets; identical composition rules for all models.
    for n in [5,10,20]:
        for s in sorted(set(sites)):
            ids=np.flatnonzero(sites==s)
            if len(ids)>=n:
                for ix in sorted({tuple(sorted(rng.choice(ids,n,replace=False))) for _ in range(30)}):evaluate(ix,'within_site')
        for design in ['mixed_random','mixed_distinct_weather']:
            seen=set()
            for _ in range(500):
                if len(seen)>=100:break
                if design=='mixed_random':ix=tuple(sorted(rng.choice(len(b),n,replace=False)))
                else:
                    # Spread across weather groups by round-robin draws.
                    pools=[list(rng.permutation(np.flatnonzero(groups==g))) for g in sorted(set(groups))]
                    chosen=[]
                    while len(chosen)<n:
                        for j in rng.permutation(len(pools)):
                            if pools[j] and len(chosen)<n:chosen.append(pools[j].pop())
                    ix=tuple(sorted(chosen))
                if len(set(sites[list(ix)]))<2 or ix in seen:continue
                seen.add(ix);evaluate(ix,design)
    z=pd.DataFrame(rows)
    if z.empty:raise RuntimeError('No supported portfolios')
    z.to_csv(o/'cross_site_portfolios.csv.gz',index=False)
    keys=['design','n','model','weighting','horizon']
    vals=['vif','rho_mean','rho_weighted','sd_ratio','n_eff_reference','portfolio_sd','independent_sd']
    # Equal site-set summaries, not independent replicates or inferential intervals.
    t=z.groupby(keys+['site_set'])[vals].median().reset_index()
    out=t.groupby(keys).agg(site_sets=('site_set','nunique'),**{v:(v,'median') for v in vals}).reset_index()
    counts=z.groupby(keys).agg(subsets=('subset','nunique'),min_windows=('windows','min'),max_windows=('windows','max')).reset_index()
    out=out.merge(counts,on=keys,validate='one_to_one');out.to_csv(o/'cross_site_summary.csv',index=False)
    t.to_csv(o/'cross_site_strata.csv',index=False)
    print(out.query("weighting=='raw' and horizon==1 and n==2").to_string(index=False))
    print(out.query("weighting=='raw' and horizon==30 and n==20").to_string(index=False))
    print(json.dumps(dict(buildings=len(b),sites=len(set(sites)),weather_groups=len(set(groups)),records=len(z),max_identity_error=float(z.identity_error.max()),note='Local-date alignment only; cross-site shared UTC not established. Site-set medians descriptive; overlapping pairs and portfolios not independent. Long horizons have few windows. Empirical RSS only.')))
if __name__=='__main__':main()

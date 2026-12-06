"""Matched five-model portfolios; descriptive weather-group cluster bootstrap."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
MODELS=['M0_weekly_profile','M1_TOWT_like','M2_OpenDSM','M3_GAM_like','M4_XGBoost']
SIZES=[2,5,10,20]
def risk(x):
    iv=np.var(x,axis=0,ddof=1).sum()
    jv=np.var(x.sum(axis=1),ddof=1)
    return (jv/iv if iv>0 else np.nan,np.sqrt(jv),np.sqrt(iv))
def paired(panel,scales,seed=42,repeats=30):
    # panel columns (building,model); identical days and subsets across models.
    buildings=sorted(set(panel.columns.get_level_values(0)))
    rng=np.random.default_rng(seed);rows=[]
    for k in SIZES:
        if k>len(buildings):continue
        seen=set()
        for _ in range(repeats if k<len(buildings) else 1):
            bs=tuple(sorted(rng.choice(buildings,k,replace=False)))
            if bs in seen:continue
            seen.add(bs)
            x=np.stack([panel.loc[:,[(b,m) for b in bs]].to_numpy(float) for m in MODELS])
            valid=np.isfinite(x).all(axis=(0,2))
            if valid.sum()<90:continue
            scale=scales.reindex(bs).to_numpy(float)
            if not np.isfinite(scale).all() or (scale<=0).any():continue
            for weighting,w,den in [('normalized',1/scale,k),('raw',np.ones(k),scale.sum())]:
                z=x*w
                week=np.stack([z[:,i:i+7,:].sum(axis=1) for i in range(0,z.shape[1]-6,7)],axis=1)
                good=np.isfinite(week).all(axis=(0,2))
                for i,m in enumerate(MODELS):
                    v,sd,ind=risk(z[i,valid])
                    vw=risk(week[i,good])[0] if good.sum()>=8 else np.nan
                    rows.append(dict(model=m,n=k,weighting=weighting,subset=';'.join(bs),days=int(valid.sum()),weeks=int(good.sum()),vif_day=v,vif_week=vw,portfolio_sd=sd/den,independent_sd=ind/den))
    return rows
def cluster_ci(values,groups,seed=42,draws=2000):
    # Equal weather-group weighting; resampling groups, not overlapping subsets.
    f=pd.DataFrame({'v':values,'group':groups}).dropna()
    v=f.groupby('group').v.median().to_numpy()
    if len(v)<3:return len(v),float(np.median(v)) if len(v) else np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed)
    s=np.median(rng.choice(v,(draws,len(v)),replace=True),axis=1)
    return len(v),float(np.median(v)),*np.quantile(s,[.025,.975])
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(d/'hourly_residuals.csv.gz',usecols=['timestamp','building_id','site_id','model','residual'])
    f.timestamp=pd.to_datetime(f.timestamp);f['day']=f.timestamp.dt.normalize()
    if f.duplicated(['timestamp','building_id','model']).any():raise ValueError('Duplicate hourly keys')
    q=f.groupby(['site_id','building_id','model','day']).residual.agg(['sum','count']).reset_index()
    q['e']=q['sum'].where(q['count'].eq(24))
    scales=pd.read_csv(d/'training_scales.csv').set_index('building_id').scale
    groups=pd.read_csv(d/'weather_groups.csv').set_index('site_id').weather_series_sha256
    rows=[]
    for site,g in q.groupby('site_id'):
        panel=g.pivot(index='day',columns=['building_id','model'],values='e').reindex(pd.date_range('2017-01-01','2017-12-31'))
        for row in paired(panel,scales):rows.append(dict(site_id=site,weather_group=groups.loc[site],**row))
    f=pd.DataFrame(rows)
    if f.empty:raise ValueError('No valid portfolios')
    f.to_csv(o/'paired_portfolios.csv',index=False)
    keys=['site_id','weather_group','weighting','n']
    metrics=['vif_day','vif_week','portfolio_sd','independent_sd']
    s=f.groupby(keys+['model'])[metrics].median().reset_index()
    s.to_csv(o/'paired_sites.csv',index=False)
    # Pair at subset level before aggregating; do not subtract unrelated medians.
    w=f.pivot(index=keys+['subset'],columns='model',values=metrics)
    out=[]
    for metric in metrics:
        for model in MODELS:
            v=w[metric][model]
            delta=v if model==MODELS[0] else v-w[metric][MODELS[0]]
            t=delta.rename('value').reset_index().groupby(keys).value.median().reset_index()
            for (weight,n),g in t.groupby(['weighting','n']):
                ng,est,lo,hi=cluster_ci(g.value,g.weather_group)
                out.append(dict(metric=metric,model=model,contrast='level' if model==MODELS[0] else 'minus_M0',weighting=weight,n=n,sites=g.site_id.nunique(),groups=ng,estimate=est,lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(o/'paired_cluster_ci.csv',index=False)
    summary=s.groupby(['model','weighting','n']).agg(sites=('site_id','nunique'),**{m:(m,'median') for m in metrics}).reset_index()
    summary.to_csv(o/'paired_summary.csv',index=False);print(summary.to_string(index=False))
    print(json.dumps(dict(records=len(f),sites=int(s.site_id.nunique()),weather_groups=int(s.weather_group.nunique()),note='Development conditional successful cohort; cluster bootstrap descriptive, exact weather groups not proven independent; no causal or compliance claim.')))
if __name__=='__main__':main()

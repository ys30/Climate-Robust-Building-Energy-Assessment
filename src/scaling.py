"""Exploratory scaling on larger within-site portfolios; fixed calendar blocks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.baseline import predict
from src.building_audit import audit

SIZES=[2,5,10,20,50,100]
def scaling(panel,scales,seed=42,repeats=50,min_days=90):
    # panel contains daily residual sums; missing days remain missing.
    rng=np.random.default_rng(seed)
    rows=[]
    n=panel.shape[1]
    for k in SIZES:
        if k>n: continue
        seen=set()
        for _ in range(repeats if k<n else 1):
            cols=tuple(sorted(rng.choice(n,k,replace=False)))
            if cols in seen: continue
            seen.add(cols)
            raw=panel.iloc[:,list(cols)]
            x0=raw.to_numpy(float)
            complete=np.isfinite(x0).all(axis=1)
            if complete.sum()<min_days: continue
            for weighting,weights in [('raw',np.ones(k)),('normalized',1/scales.reindex(raw.columns).to_numpy())]:
                if not np.isfinite(weights).all() or (weights<=0).any(): continue
                x=x0*weights
                z=x[complete]
                iv=float(np.var(z,axis=0,ddof=1).sum())
                jv=float(np.var(z.sum(axis=1),ddof=1))
                # Nonoverlapping 7-day blocks on actual calendar; shared validity for both estimators.
                start=np.arange(0,len(x)-6,7)
                weekly=np.stack([x[i:i+7].sum(axis=0) for i in start])
                weekly=weekly[np.isfinite(weekly).all(axis=1)]
                iw=float(np.var(weekly,axis=0,ddof=1).sum()) if len(weekly)>=8 else np.nan
                jw=float(np.var(weekly.sum(axis=1),ddof=1)) if len(weekly)>=8 else np.nan
                rows.append(dict(n=k,weighting=weighting,buildings=';'.join(raw.columns),days=int(complete.sum()),weeks=len(weekly),vif_day=jv/iv if iv>0 else np.nan,vif_week=jw/iw if iw>0 else np.nan,portfolio_sd=float(np.sqrt(jv)/k) if weighting=='normalized' else float(np.sqrt(jv)/scales.reindex(raw.columns).sum()),independent_sd=float(np.sqrt(iv)/k) if weighting=='normalized' else float(np.sqrt(iv)/scales.reindex(raw.columns).sum()),mean_error=float(z.sum(axis=1).mean()/k) if weighting=='normalized' else float(z.sum(axis=1).mean()/scales.reindex(raw.columns).sum())))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');p.add_argument('--per-site',type=int,default=100);a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    meta,meters,w=[pd.read_csv(d/n) for n in ['metadata.csv','electricity.csv','weather.csv']]
    eligible=audit(meta,meters,w);eligible=eligible[eligible.train_eligible & eligible.report_available].sort_values('building_id')
    meters.timestamp=pd.to_datetime(meters.timestamp);w.timestamp=pd.to_datetime(w.timestamp);w.airTemperature=pd.to_numeric(w.airTemperature,errors='coerce')
    dates=pd.date_range('2017-01-01','2017-12-31',freq='D')
    rng=np.random.default_rng(42);rows=[];sample=[]; failures=[]
    for site,g in eligible.groupby('site_id'):
        selected=g.iloc[np.sort(rng.choice(len(g),min(a.per_site,len(g)),replace=False))]
        panels={};scales={}
        for m in selected.itertuples():
            sample.append(dict(site_id=site,building_id=m.building_id))
            y=meters[['timestamp',m.building_id]].rename(columns={m.building_id:'load'}).merge(w.loc[w.site_id.eq(site),['timestamp','airTemperature']],on='timestamp',validate='one_to_one')
            y.load=pd.to_numeric(y.load,errors='coerce')
            y=y[np.isfinite(y.load)&y.load.ge(0)&y.airTemperature.between(-90,60)].sort_values('timestamp')
            train=y[y.timestamp.dt.year.eq(2016)];test=y[y.timestamp.dt.year.eq(2017)]
            scale=train.load.mean()*24
            if not np.isfinite(scale) or scale<=0:
                failures.append(dict(building_id=m.building_id,reason='invalid training scale'));continue
            scales[m.building_id]=scale
            for model,pred in predict(train,test).items():
                f=pd.DataFrame({'day':test.timestamp.dt.normalize(),'e':pred-test.load.to_numpy()})
                daily=f.groupby('day').e.agg(['sum','count'])
                panels.setdefault(model,{})[m.building_id]=daily['sum'].where(daily['count'].eq(24)).reindex(dates)
        for model,series in panels.items():
            for row in scaling(pd.DataFrame(series,index=dates),pd.Series(scales)):
                rows.append(dict(site_id=site,model=model,**row))
    pd.DataFrame(sample).to_csv(o/'scaling_sample.csv',index=False)
    pd.DataFrame(failures,columns=['building_id','reason']).to_csv(o/'scaling_failures.csv',index=False)
    f=pd.DataFrame(rows);f.to_csv(o/'scaling_portfolios.csv',index=False)
    if f.empty: raise ValueError('No eligible portfolios')
    metrics=['vif_day','vif_week','portfolio_sd','independent_sd','mean_error']
    site=f.groupby(['site_id','model','weighting','n'])[metrics].median().reset_index()
    site.to_csv(o/'scaling_site.csv',index=False)
    summary=site.groupby(['model','weighting','n']).agg(sites=('site_id','nunique'),**{m:(m,'median') for m in metrics}).reset_index()
    summary.to_csv(o/'scaling_summary.csv',index=False)
    # Balanced-site comparisons: use same sites across sizes for each maximum size.
    balanced=[]
    for (model,weighting),g in site.groupby(['model','weighting']):
        for max_n in SIZES:
            ns=[k for k in SIZES if k<=max_n]
            valid=[s for s,h in g.groupby('site_id') if set(ns).issubset(h.n)]
            if not valid: continue
            h=g[g.site_id.isin(valid)&g.n.isin(ns)]
            for k,z in h.groupby('n'):
                balanced.append(dict(model=model,weighting=weighting,max_n=max_n,n=k,sites=len(valid),**{m:z[m].median() for m in metrics}))
    pd.DataFrame(balanced).to_csv(o/'scaling_balanced.csv',index=False)
    print(summary.to_string(index=False))
    print(json.dumps(dict(buildings=len(sample),sites=len(set(x['site_id'] for x in sample)),portfolio_records=len(f),failures=len(failures),note='Development analysis; overlapping subsets; unequal complete-day sets; no coverage claim; within-site only.')))
if __name__=='__main__':main()

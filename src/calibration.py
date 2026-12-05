"""Development-only forward portfolio interval assessment on nonoverlapping 30-day windows."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.portfolio import block_totals

def evaluate(panel,block=7,draws=1000,seed=42):
    # Daily complete aligned panel; retain calendar gaps rather than compressing.
    p=panel.reindex(pd.date_range('2017-01-01','2017-12-31'))
    a=p.iloc[:181].to_numpy(float); b=p.iloc[181:].to_numpy(float)
    valid=np.isfinite(a).all(axis=1)
    starts=np.array([i for i in range(len(a)-block+1) if valid[i:i+block].all()])
    if len(starts)<30:return []
    rng=np.random.default_rng(seed); n=a.shape[1]; horizon=30
    mu=a[valid].mean(axis=0); centered=a-mu
    k=(horizon+block-1)//block
    sims={}
    # IID Gaussian comparator includes bias estimated only on calibration days.
    sd=np.sqrt(horizon*np.var(a[valid],axis=0,ddof=1).sum())
    sims['U0_iid_gaussian']=rng.normal(horizon*mu.sum(),sd,draws)
    for sync,name in [(False,'U1_independent_blocks'),(True,'U2_synchronous_blocks')]:
        idx=rng.choice(starts,size=(draws,k,1 if sync else n))
        inds=(idx[:,:,None,:]+np.arange(block)[None,None,:,None]).reshape(draws,k*block,-1)[:,:horizon]
        sims[name]=centered[inds,np.arange(n)].sum(axis=(1,2))+horizon*mu.sum()
    rows=[]
    for start in range(0,len(b)-horizon+1,horizon):
        z=b[start:start+horizon]
        if not np.isfinite(z).all():continue
        actual=float(z.sum())
        for method,s in sims.items():
            for level in [.90,.95]:
                lo,hi=np.quantile(s,[(1-level)/2,(1+level)/2])
                # For estimated savings S_hat, truth interval is [S_hat-hi,S_hat-lo].
                rows.append(dict(method=method,level=level,block=block,n=n,window_start=str(p.index[181+start].date()),error=actual,lo=float(lo),hi=float(hi),covered=int(lo<=actual<=hi),width=float((hi-lo)/n),false_positive=int(actual>hi),cal_days=int(valid.sum())))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='results/hourly_residuals.csv.gz');p.add_argument('--output',default='results');a=p.parse_args()
    f=pd.read_csv(a.input);f.timestamp=pd.to_datetime(f.timestamp);f['day']=f.timestamp.dt.normalize()
    o=Path(a.output);o.mkdir(parents=True,exist_ok=True);rows=[]
    for (site,model),g in f.groupby(['site_id','model']):
        d=g.groupby(['day','building_id']).agg(e=('residual','sum'),actual=('actual','sum'),hours=('timestamp','nunique')).reset_index()
        d=d[d.hours.eq(24)]
        # Calibration-only energy scale; no report-period outcome used for normalization.
        scale=d[d.day<'2017-07-01'].groupby('building_id').actual.mean()
        d['scale']=d.building_id.map(scale);d=d[d.scale.gt(0)]
        d['e']=d.e/d.scale
        panel=d.pivot(index='day',columns='building_id',values='e')
        if panel.shape[1]<2:continue
        for block in [7,14,30]:
            for row in evaluate(panel,block=block):rows.append(dict(site_id=site,model=model,**row))
    out=pd.DataFrame(rows)
    if out.empty:raise ValueError('No valid calibration windows')
    out.to_csv(o/'calibration_windows.csv',index=False)
    keys=['model','method','level','block']
    site=out.groupby(keys+['site_id']).agg(coverage=('covered','mean'),width=('width','mean'),false_positive=('false_positive','mean'),windows=('covered','size')).reset_index()
    site.to_csv(o/'calibration_sites.csv',index=False)
    summary=site.groupby(keys).agg(sites=('site_id','nunique'),windows=('windows','sum'),coverage=('coverage','mean'),width=('width','mean'),false_positive=('false_positive','mean')).reset_index()
    summary.to_csv(o/'calibration_summary.csv',index=False)
    print(summary.to_string(index=False));print(json.dumps(dict(records=len(out),sites=int(out.site_id.nunique()),note='Development pseudo-report; zero incremental intervention is assumed for diagnostic only; no confirmed untreated status; U0 not ASHRAE; no independent site validation.')))
if __name__=='__main__':main()

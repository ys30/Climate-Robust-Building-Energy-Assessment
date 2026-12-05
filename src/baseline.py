"""v3.3 exploratory baseline pilot; not a certified CalTRACK implementation."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from src.building_audit import audit

def features(ts,temp):
    h=ts.dt.dayofweek.to_numpy()*24+ts.dt.hour.to_numpy()
    # Fixed piecewise linear temperature response, interacted with weekday occupancy proxy.
    t=np.asarray(temp,float)
    z=np.column_stack([t-18]+[np.maximum(t-k,0) for k in [0,10,18,25,32]])
    occupied=((ts.dt.dayofweek<5)&ts.dt.hour.between(8,17)).to_numpy()
    return np.column_stack([np.eye(168)[h],z,z*occupied[:,None]])

def predict(train,test):
    h=train.timestamp.dt.dayofweek*24+train.timestamp.dt.hour
    table=train.groupby(h).load.mean()
    ht=test.timestamp.dt.dayofweek*24+test.timestamp.dt.hour
    naive=ht.map(table).fillna(train.load.mean()).to_numpy()
    a=features(train.timestamp,train.airTemperature); b=features(test.timestamp,test.airTemperature)
    coef=np.linalg.lstsq(a,train.load.to_numpy(),rcond=1e-10)[0]
    return {'M0_weekly_profile':naive,'M1_TOWT_like':b@coef}

def weather_groups(weather):
    w=weather.copy();w.timestamp=pd.to_datetime(w.timestamp)
    groups={}
    for site,g in w.groupby('site_id'):
        x=g.sort_values('timestamp')[['timestamp','airTemperature']]
        digest=hashlib.sha256(pd.util.hash_pandas_object(x,index=False).values.tobytes()).hexdigest()
        groups[site]=digest
    return groups

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');p.add_argument('--per-site',type=int,default=5);a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    meta,meters,w=[pd.read_csv(d/n) for n in ['metadata.csv','electricity.csv','weather.csv']]
    eligibility=audit(meta,meters,w)
    w.timestamp=pd.to_datetime(w.timestamp);meters.timestamp=pd.to_datetime(meters.timestamp)
    w.airTemperature=pd.to_numeric(w.airTemperature,errors='coerce')
    groups=weather_groups(w)
    pd.DataFrame(list(groups.items()),columns=['site_id','weather_series_sha256']).to_csv(o/'weather_groups.csv',index=False)
    eligible=eligibility[eligibility.train_eligible & eligibility.report_available].sort_values('building_id')
    # deterministic site-balanced sample, no test error screening
    rng=np.random.default_rng(42)
    selected=pd.concat([g.iloc[np.sort(rng.choice(len(g),min(a.per_site,len(g)),replace=False))] for _,g in eligible.groupby('site_id')])
    selected.to_csv(o/'pilot_sample.csv',index=False)
    metrics=[]; residuals=[]
    for m in selected.itertuples():
        y=meters[['timestamp',m.building_id]].rename(columns={m.building_id:'load'})
        y=y.merge(w.loc[w.site_id.eq(m.site_id),['timestamp','airTemperature']],on='timestamp',validate='one_to_one')
        y.load=pd.to_numeric(y.load,errors='coerce')
        y=y[np.isfinite(y.load)&y.load.ge(0)&y.airTemperature.between(-90,60)].sort_values('timestamp')
        train=y[y.timestamp.dt.year.eq(2016)];test=y[y.timestamp.dt.year.eq(2017)]
        for model,pred in predict(train,test).items():
            e=pred-test.load.to_numpy(); denom=test.load.sum()
            metrics.append(dict(building_id=m.building_id,site_id=m.site_id,model=model,n=len(e),rmse=float(np.sqrt(np.mean(e**2))),mean_bias=float(e.mean()),signed_energy_error=float(e.sum()/denom) if denom>0 else np.nan,absolute_energy_error=float(abs(e.sum())/denom) if denom>0 else np.nan,cvrmse=float(np.sqrt(np.mean(e**2))/test.load.mean()) if denom>0 else np.nan,negative_prediction_fraction=float(np.mean(pred<0))))
            residuals.append(pd.DataFrame(dict(timestamp=test.timestamp.to_numpy(),building_id=m.building_id,site_id=m.site_id,model=model,actual=test.load.to_numpy(),prediction=pred,residual=e)))
    m=pd.DataFrame(metrics);m.to_csv(o/'baseline_metrics.csv',index=False)
    pd.concat(residuals,ignore_index=True).to_csv(o/'hourly_residuals.csv.gz',index=False,compression='gzip')
    summary={'buildings':len(selected),'sites':selected.site_id.nunique(),'distinct_exact_weather_series':len(set(groups.values())),'median_metrics':m.groupby('model')[['absolute_energy_error','cvrmse','signed_energy_error']].median().to_dict('index'),'note':'observed 2017 pseudo-report; no known intervention labels; local time only; M1 TOWT-inspired, not official CalTRACK.'}
    (o/'baseline_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary))
if __name__=='__main__':main()

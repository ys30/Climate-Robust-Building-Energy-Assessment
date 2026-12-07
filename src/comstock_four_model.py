"""Four-model cross-year benchmark; separate full-year OpenDSM eligibility probe."""
import argparse,hashlib,io,json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import wasserstein_distance
from src.comstock_alignment import download,weather_key,COUNTY,LOAD
from src.baseline import predict
from src.multimodel import advanced
from opendsm import eemeter as em
from src.five_model import to_input
TEMP='Dry Bulb Temperature [°C]'
def align(load,weather,year,policy):
    t=pd.to_datetime(load.timestamp)
    if t.duplicated().any() or not t.sort_values().diff().dropna().eq(pd.Timedelta(minutes=15)).all():raise ValueError('Invalid load clock')
    # End-labelled quarter-hours: assign each to its interval start before summing.
    y=pd.DataFrame({'timestamp':(t-pd.Timedelta(minutes=15)).dt.floor('h'),'load':load[LOAD]})
    y=y.groupby('timestamp').load.agg(['sum','count']).reset_index().rename(columns={'sum':'load'})
    y=y[y['count'].eq(4)].drop(columns='count')
    w=pd.DataFrame({'timestamp':pd.to_datetime(weather.date_time)-pd.Timedelta(hours=1),'airTemperature':weather[TEMP]})
    if w.timestamp.duplicated().any():raise ValueError('Duplicate weather labels')
    if policy=='noleap_positional':
        # Alternative hypothesis: simulation used 365 weather days excluding Feb 29.
        w=w[~(w.timestamp.dt.month.eq(2)&w.timestamp.dt.day.eq(29))].sort_values('timestamp').reset_index(drop=True)
        y=y.sort_values('timestamp').reset_index(drop=True)
        if len(y)!=len(w):raise ValueError('Positional length mismatch')
        y['timestamp']=w.timestamp
    y=y.merge(w,on='timestamp',validate='one_to_one')
    y=y[~(y.timestamp.dt.month.eq(2)&y.timestamp.dt.day.eq(29))]
    return y[np.isfinite(y.load)&y.load.ge(0)&y.airTemperature.between(-90,60)].copy()
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    sample=pd.read_csv(d/'weather_pilot_candidates.csv').merge(pd.read_csv(d/'comstock_candidate_pairs.csv'),on=['state','building_id'],validate='one_to_one')
    wa=pd.read_csv(d/'weather_schema.csv').set_index(['year','county']).sha256
    la=pd.read_csv(d/'load_clock_audit.csv').set_index(['year','state','building_id']).sha256
    cache={};rows=[];status=[];res=[];eligibility=[]
    def checked(key,sha):
        raw=download(key)
        if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Source SHA256 mismatch')
        return raw
    for m in sample.to_dict('records'):
        b=m['building_id'];county=m[COUNTY+'_2012'];state=m['state']
        try:
            loads={};weathers={}
            for year in [2012,2018]:
                k=(year,county)
                if k not in cache:cache[k]=pd.read_csv(io.BytesIO(checked(weather_key(year,county),wa.loc[k])))
                weathers[year]=cache[k]
                loads[year]=pq.read_table(io.BytesIO(checked(m[f'key_{year}'],la.loc[(year,state,b)])),columns=['timestamp','bldg_id',LOAD]).to_pandas()
                if not loads[year].bldg_id.eq(b).all():raise ValueError('ID mismatch')
            for policy in ['literal_clock','noleap_positional']:
                panel={y:align(loads[y],weathers[y],y,policy) for y in [2012,2018]}
                # Common calendar labels, no Feb29 or unmatched Dec31; identical H2 test support.
                for y,f in panel.items():f['key']=f.timestamp.dt.strftime('%m-%d %H')
                common=set(panel[2012].key)&set(panel[2018].key)
                panel={y:f[f.key.isin(common)] for y,f in panel.items()}
                for train_year in [2012,2018]:
                    tr=panel[train_year];tr=tr[tr.timestamp.dt.month<=6]
                    # Check strict OpenDSM on the actual six-month training window.
                    # Do not waive sufficiency or silently change training horizon.
                    try:
                        base=em.HourlyBaselineData(to_input(tr),is_electricity_data=True)
                        dq=str(base.disqualification)
                        eligibility.append(dict(building_id=b,state=state,policy=policy,train_year=train_year,passed=not bool(base.disqualification),detail=dq))
                    except Exception as exc:
                        eligibility.append(dict(building_id=b,state=state,policy=policy,train_year=train_year,passed=False,detail=type(exc).__name__+': '+str(exc)))
                    for test_year in [2012,2018]:
                        te=panel[test_year];te=te[te.timestamp.dt.month>6]
                        if len(tr)<4000 or len(te)<4000 or te.load.mean()<=0:raise ValueError('Insufficient common support')
                        shift=wasserstein_distance(tr.airTemperature,te.airTemperature)
                        preds={**predict(tr,te),**advanced(tr,te)}
                        if not all(np.isfinite(v).all() for v in preds.values()):raise ValueError('Nonfinite predictions')
                        for model,pred in preds.items():
                            e=pred-te.load.to_numpy()
                            rows.append(dict(building_id=b,state=state,county=county,policy=policy,train_year=train_year,test_year=test_year,model=model,hours=len(te),cvrmse=np.sqrt(np.mean(e**2))/te.load.mean(),signed_error=e.sum()/te.load.sum(),abs_error=abs(e.sum())/te.load.sum(),wasserstein_c=shift))
                            daily=pd.DataFrame({'day':te.timestamp.dt.normalize(),'residual':e}).groupby('day').residual.agg(['sum','count']).reset_index()
                            daily=daily[daily['count'].eq(24)].rename(columns={'sum':'residual'}).drop(columns='count')
                            res.append(daily.assign(building_id=b,state=state,county=county,policy=policy,train_year=train_year,test_year=test_year,model=model,scale=24*tr.load.mean()))
            status.append(dict(building_id=b,state=state,error=''))
        except Exception as e:status.append(dict(building_id=b,state=state,error=str(e)))
    pd.DataFrame(eligibility).to_csv(o/'opendsm_h1_eligibility.csv',index=False)
    if eligibility:print(pd.DataFrame(eligibility).groupby(['policy','train_year','passed']).size().to_string())
    s=pd.DataFrame(status);s.to_csv(o/'pilot_status.csv',index=False)
    f=pd.DataFrame(rows)
    if f.empty:raise RuntimeError('No successful fits')
    # Exclude any partially completed building from all comparisons.
    good=s[s.error.eq('')][['state','building_id']]
    f=f.merge(good,on=['state','building_id']);f.to_csv(o/'pilot_metrics.csv',index=False)
    if res:pd.concat(res,ignore_index=True).merge(good,on=['state','building_id']).to_csv(o/'pilot_daily_residuals.csv.gz',index=False,compression='gzip')
    summary=f.groupby(['policy','train_year','test_year','model'])[['cvrmse','abs_error','signed_error','wasserstein_c']].median().reset_index()
    summary.to_csv(o/'pilot_summary.csv',index=False);print(summary.to_string(index=False))
    print(json.dumps(dict(attempted=len(s),successful=len(good),records=len(f),note='M0/M1/M3/M4; strict OpenDSM H1 eligibility only; competing calendar assumptions not verified simulation truth. H1 train and H2 same/cross-year matched support; seasonal shift confounding remains.')))
    if good.empty:raise RuntimeError('No complete building fits')
if __name__=='__main__':main()

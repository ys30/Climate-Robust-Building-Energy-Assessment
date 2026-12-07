"""Full-year bidirectional cross-year comparison; strict OpenDSM gate, matched five-model subset."""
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
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=8);a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    sample=pd.read_csv(d/'strict_candidates.csv').merge(pd.read_csv(d/'comstock_candidate_pairs.csv'),on=['state','building_id'],validate='one_to_one')
    # A simulation ID can appear in multiple allocation states. Use one deterministic representative
    # only if every reported simulated county agrees; do not count the same ID multiple times.
    geo=COUNTY+'_2012'
    conflicts=sample.groupby('building_id')[geo].nunique(dropna=False)
    sample=sample[~sample.building_id.isin(conflicts[conflicts.ne(1)].index)].copy()
    sample=sample[sample[geo].eq(sample[COUNTY+'_2018']) & ~sample[geo].astype(str).str.startswith('G15')]
    sample=sample.sort_values(['building_id','state']).drop_duplicates('building_id')
    if not 0<=a.shard<a.shards:raise ValueError('Invalid shard')
    sample=sample.iloc[a.shard::a.shards].copy()
    sample.to_csv(o/'selected.csv',index=False)
    hashes=[]
    wa=pd.read_csv(d/'weather_schema.csv').set_index(['year','county']).sha256
    la=pd.read_csv(d/'load_clock_audit.csv').set_index(['year','state','building_id']).sha256
    cache={};rows=[];status=[];res=[];eligibility=[];m2rows=[];m2res=[]
    def checked(key,sha):
        raw=download(key)
        digest=hashlib.sha256(raw).hexdigest()
        if sha is not None and digest!=sha:raise ValueError('Source SHA256 mismatch')
        hashes.append(dict(key=key,sha256=digest,pilot_hash_verified=sha is not None))
        return raw
    for m in sample.to_dict('records'):
        b=m['building_id'];county=m[COUNTY+'_2012'];state=m['state']
        try:
            loads={};weathers={}
            for year in [2012,2018]:
                k=(year,county)
                if k not in cache:cache[k]=pd.read_csv(io.BytesIO(checked(weather_key(year,county),wa.get(k))))
                weathers[year]=cache[k]
                loads[year]=pq.read_table(io.BytesIO(checked(m[f'key_{year}'],la.get((year,state,b)))),columns=['timestamp','bldg_id',LOAD]).to_pandas()
                if not loads[year].bldg_id.eq(b).all():raise ValueError('ID mismatch')
            for policy in ['literal_clock','noleap_positional']:
                panel={y:align(loads[y],weathers[y],y,policy) for y in [2012,2018]}
                # Common calendar labels, no Feb29 or unmatched Dec31; identical H2 test support.
                for y,f in panel.items():f['key']=f.timestamp.dt.strftime('%m-%d %H')
                common=set(panel[2012].key)&set(panel[2018].key)
                panel={y:f[f.key.isin(common)] for y,f in panel.items()}
                for train_year in [2012,2018]:
                    tr=panel[train_year].copy()
                    test_year=2018 if train_year==2012 else 2012
                    te=panel[test_year].copy()
                    if len(tr)<8000 or len(te)<8000 or min(tr.load.mean(),te.load.mean())<=0:raise ValueError('Insufficient full-year support')
                    shift=wasserstein_distance(tr.airTemperature,te.airTemperature)
                    preds={**predict(tr,te),**advanced(tr,te)}
                    if not all(np.isfinite(v).all() for v in preds.values()):raise ValueError('Nonfinite predictions')
                    def record(predictions,target,rr,dd):
                        for model,pred in predictions.items():
                            e=np.asarray(pred)-target.load.to_numpy()
                            rr.append(dict(building_id=b,state=state,county=county,policy=policy,train_year=train_year,test_year=test_year,model=model,hours=len(target),cvrmse=np.sqrt(np.mean(e**2))/target.load.mean(),signed_error=e.sum()/target.load.sum(),abs_error=abs(e.sum())/target.load.sum(),wasserstein_c=shift))
                            daily=pd.DataFrame({'day':target.timestamp.dt.normalize(),'residual':e}).groupby('day').residual.agg(['sum','count']).reset_index()
                            daily=daily[daily['count'].eq(24)].rename(columns={'sum':'residual'}).drop(columns='count')
                            dd.append(daily.assign(building_id=b,state=state,county=county,policy=policy,train_year=train_year,test_year=test_year,model=model,scale=24*tr.load.mean()))
                    record(preds,te,rows,res)
                    stage='baseline_data'
                    try:
                        base=em.HourlyBaselineData(to_input(tr),is_electricity_data=True)
                        if base.disqualification:raise ValueError(str(base.disqualification))
                        stage='fit';model=em.HourlyModel();model.fit(base)
                        if model.disqualification:raise ValueError(str(model.disqualification))
                        stage='reporting_data';report=em.HourlyReportingData(to_input(te),is_electricity_data=True)
                        if report.disqualification:raise ValueError(str(report.disqualification))
                        stage='predict';pr=model.predict(report)
                        if not isinstance(pr.index,pd.DatetimeIndex):raise ValueError('Invalid prediction index')
                        pr=pr[['predicted']].copy()
                        if pr.index.tz is not None:pr.index=pr.index.tz_localize(None)
                        common=te.assign(**preds).merge(pr,left_on='timestamp',right_index=True,validate='one_to_one')
                        common=common[common.load.gt(0)&np.isfinite(common[list(preds)+['predicted']]).all(axis=1)]
                        if len(common)<8000:raise ValueError('Insufficient five-model common observed hours')
                        record({**{k:common[k].to_numpy() for k in preds},'M2_OpenDSM':common.predicted.to_numpy()},common,m2rows,m2res)
                        eligibility.append(dict(building_id=b,state=state,policy=policy,train_year=train_year,passed=True,stage='done',detail=''))
                    except Exception as exc:
                        eligibility.append(dict(building_id=b,state=state,policy=policy,train_year=train_year,passed=False,stage=stage,detail=type(exc).__name__+': '+str(exc)))
            status.append(dict(building_id=b,state=state,error=''))
        except Exception as e:status.append(dict(building_id=b,state=state,error=str(e)))
    pd.DataFrame(hashes).drop_duplicates().to_csv(o/'source_hashes.csv',index=False)
    pd.DataFrame(eligibility).to_csv(o/'opendsm_full_year_status.csv',index=False)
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
    print(json.dumps(dict(attempted=len(s),successful=len(good),records=len(f),note='Sharded full-year cross-year only; four-model cohort and strict five-model complete subset separate; synthetic UTC for OpenDSM API, not physical timezone; calendar hypotheses unresolved.')))
    if m2rows:
        mm=pd.DataFrame(m2rows).merge(good,on=['state','building_id'])
        # Only buildings succeeding in both directions and both policies.
        counts=mm[mm.model.eq('M2_OpenDSM')].groupby(['state','building_id']).size()
        matched=counts[counts.eq(4)].reset_index()[['state','building_id']]
        mm=mm.merge(matched,on=['state','building_id'])
        mm.to_csv(o/'five_model_metrics.csv',index=False)
        pd.concat(m2res,ignore_index=True).merge(matched,on=['state','building_id']).to_csv(o/'five_model_daily_residuals.csv.gz',index=False,compression='gzip')
        print('Strict complete five-model buildings',len(matched))
        if len(mm):print(mm.groupby(['policy','train_year','test_year','model'])[['cvrmse','abs_error','signed_error']].median().to_string())
    else:print('No strict OpenDSM fits; four-model results retained')
    if good.empty:raise RuntimeError('No complete building fits')
if __name__=='__main__':main()

"""Pinned OpenDSM integration smoke test on BDG2 local clock labels.
UTC tagging is a synthetic clock convention, NOT verified physical UTC.
Do not use these results for cross-site alignment or final industry validation.
"""
import argparse,json,importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
from opendsm import eemeter as em
from src.baseline import predict
from src.multimodel import advanced
from src.building_audit import audit

def to_input(y):
    z=y.set_index('timestamp').sort_index()
    z.index=z.index.tz_localize('UTC')
    return pd.DataFrame({'observed':z.load.where(z.load>0),'temperature':z.airTemperature*1.8+32},index=z.index)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    meta,meters,w=[pd.read_csv(d/n) for n in ['metadata.csv','electricity.csv','weather.csv']]
    eligible=audit(meta,meters,w);eligible=eligible[eligible.train_eligible & eligible.report_available].sort_values('building_id')
    meters.timestamp=pd.to_datetime(meters.timestamp);w.timestamp=pd.to_datetime(w.timestamp)
    w.airTemperature=pd.to_numeric(w.airTemperature,errors='coerce');w.loc[~w.airTemperature.between(-90,60),'airTemperature']=np.nan
    cohort=pd.read_csv(d/'multimodel_status.csv')
    cohort=cohort[cohort.status.eq('success')]
    selected=eligible[eligible.building_id.isin(cohort.building_id)].copy()
    if set(selected.building_id)!=set(cohort.building_id):raise ValueError('Cohort mismatch')
    selected.to_csv(o/'opendsm_sample.csv',index=False)
    status=[];rows=[];res=[];scales=[]
    for m in selected.itertuples():
        stage='input'; dq={}
        try:
            y=meters[['timestamp',m.building_id]].rename(columns={m.building_id:'load'}).merge(w.loc[w.site_id.eq(m.site_id),['timestamp','airTemperature']],on='timestamp',how='left',validate='one_to_one')
            y.load=pd.to_numeric(y.load,errors='coerce')
            y.loc[~np.isfinite(y.load)|y.load.lt(0),'load']=np.nan
            tr=y[y.timestamp.dt.year.eq(2016)];te=y[y.timestamp.dt.year.eq(2017)]
            stage='baseline_data';b=em.HourlyBaselineData(to_input(tr),is_electricity_data=True)
            dq['baseline']=str(b.disqualification)
            stage='fit';model=em.HourlyModel();model.fit(b)
            dq['model']=str(model.disqualification)
            stage='reporting_data';report=em.HourlyReportingData(to_input(te),is_electricity_data=True)
            dq['reporting']=str(report.disqualification)
            if report.disqualification:raise ValueError('Strict reporting data disqualification')
            stage='predict';pr=model.predict(report)
            stage='matched_comparison'
            if not isinstance(pr.index,pd.DatetimeIndex):raise ValueError('Unexpected prediction index')
            pr=pr[['predicted']].copy();pr.index=pr.index.tz_localize(None) if pr.index.tz is not None else pr.index
            # Compare on the same original observed hours, never imputed reporting outcomes.
            tr0=tr[tr.load.gt(0)&tr.airTemperature.notna()];te0=te[te.load.gt(0)&te.airTemperature.notna()].copy()
            for key,val in {**predict(tr0,te0),**advanced(tr0,te0)}.items():te0[key]=val
            te0=te0.merge(pr.rename(columns={'predicted':'M2_OpenDSM'}),left_on='timestamp',right_index=True,validate='one_to_one')
            cols=['M0_weekly_profile','M1_TOWT_like','M2_OpenDSM','M3_GAM_like','M4_XGBoost']
            te0=te0[np.isfinite(te0[cols]).all(axis=1)]
            if te0.empty:raise ValueError('No common observed hours')
            scales.append(dict(building_id=m.building_id,site_id=m.site_id,scale=24*tr0.load.mean()))
            for key in cols:
                e=te0[key]-te0.load
                rows.append(dict(building_id=m.building_id,site_id=m.site_id,model=key,n=len(e),cvrmse=float(np.sqrt(np.mean(e**2))/te0.load.mean()),signed_energy_error=float(e.sum()/te0.load.sum()),absolute_energy_error=float(abs(e.sum())/te0.load.sum())))
                res.append(pd.DataFrame(dict(timestamp=te0.timestamp,building_id=m.building_id,site_id=m.site_id,model=key,actual=te0.load,prediction=te0[key],residual=e)))
            status.append(dict(building_id=m.building_id,site_id=m.site_id,status='success',stage='done',detail=json.dumps(dq)))
        except Exception as exc:
            status.append(dict(building_id=m.building_id,site_id=m.site_id,status='failed',stage=stage,detail=json.dumps(dq)+' '+type(exc).__name__+': '+str(exc)))
    pd.DataFrame(scales).to_csv(o/'training_scales.csv',index=False)
    s=pd.DataFrame(status);s.to_csv(o/'opendsm_status.csv',index=False)
    f=pd.DataFrame(rows);f.to_csv(o/'opendsm_metrics.csv',index=False)
    if res:pd.concat(res,ignore_index=True).to_csv(o/'hourly_residuals.csv.gz',index=False,compression='gzip')
    summary=dict(version=importlib.metadata.version('opendsm'),attempted=len(s),successful=int(s.status.eq('success').sum()),failures=s[s.status.eq('failed')].groupby('stage').size().to_dict(),median_metrics=f.groupby('model')[['cvrmse','absolute_energy_error','signed_energy_error']].median().to_dict('index') if not f.empty else {},note='Synthetic UTC tags on local clock labels for integration only; DST and physical alignment unverified; strict library defaults; common positive observed hours only.')
    (o/'opendsm_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary));print(s[['building_id','status','stage','detail']].to_string(index=False))
    if not res:raise RuntimeError('No successful strict OpenDSM fits; inspect status artifact')
if __name__=='__main__':main()

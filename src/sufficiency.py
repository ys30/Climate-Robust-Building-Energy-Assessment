"""Audit strict OpenDSM baseline eligibility before expanding model fits.
Synthetic clock only; compare zero handling without declaring physical time alignment.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from opendsm import eemeter as em
from src.building_audit import audit

def monthly_counts(y):
    z=y.copy()
    z['valid_nonnegative']=np.isfinite(z.load)&z.load.ge(0)
    z['valid_positive']=np.isfinite(z.load)&z.load.gt(0)
    z['valid_temperature']=z.airTemperature.between(-90,60)
    z['month']=z.timestamp.dt.month
    return z.groupby('month')[['valid_nonnegative','valid_positive','valid_temperature']].sum().reindex(range(1,13),fill_value=0)

def check(y,zero_missing):
    z=y.set_index('timestamp').sort_index()
    z.index=z.index.tz_localize('UTC')
    observed=z.load.where(z.load.gt(0) if zero_missing else z.load.ge(0))
    inp=pd.DataFrame({'observed':observed,'temperature':z.airTemperature*1.8+32},index=z.index)
    try:
        b=em.HourlyBaselineData(inp,is_electricity_data=True)
        dq=b.disqualification
        return not bool(dq),';'.join(str(getattr(v,'qualified_name',v)) for v in dq),''
    except Exception as e:
        return False,'',type(e).__name__+': '+str(e)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    meta,meters,w=[pd.read_csv(d/n) for n in ['metadata.csv','electricity.csv','weather.csv']]
    eligible=audit(meta,meters,w);eligible=eligible[eligible.train_eligible].sort_values('building_id')
    meters.timestamp=pd.to_datetime(meters.timestamp);w.timestamp=pd.to_datetime(w.timestamp)
    w.airTemperature=pd.to_numeric(w.airTemperature,errors='coerce');w.loc[~w.airTemperature.between(-90,60),'airTemperature']=np.nan
    meters=meters[meters.timestamp.dt.year.eq(2016)];w=w[w.timestamp.dt.year.eq(2016)]
    rows=[];months=[]
    for m in eligible.itertuples():
        y=meters[['timestamp',m.building_id]].rename(columns={m.building_id:'load'}).merge(w.loc[w.site_id.eq(m.site_id),['timestamp','airTemperature']],on='timestamp',how='left',validate='one_to_one')
        y.load=pd.to_numeric(y.load,errors='coerce');y.loc[~np.isfinite(y.load)|y.load.lt(0),'load']=np.nan
        counts=monthly_counts(y).reset_index();counts['building_id']=m.building_id;counts['site_id']=m.site_id;months.append(counts)
        for policy in ['positive_only','nonnegative']:
            passed,dq,error=check(y,policy=='positive_only')
            rows.append(dict(building_id=m.building_id,site_id=m.site_id,timezone=m.timezone,policy=policy,passed=passed,disqualification=dq,error=error,zero_hours=int(y.load.eq(0).sum()),report_available=m.report_available))
    f=pd.DataFrame(rows);f.to_csv(o/'sufficiency_buildings.csv',index=False);pd.concat(months).to_csv(o/'monthly_counts.csv',index=False)
    site=f.groupby(['site_id','policy']).agg(attempted=('passed','size'),passed=('passed','sum')).reset_index();site.to_csv(o/'sufficiency_sites.csv',index=False)
    print(f.groupby('policy').agg(attempted=('passed','size'),passed=('passed','sum')).to_string())
    print(f.groupby(['policy','disqualification'],dropna=False).size().to_string())
    print(json.dumps({'buildings':len(eligible),'exceptions':int(f.error.ne('').sum()),'note':'baseline eligibility only; synthetic UTC labels; zero policy sensitivity, not a decision to override official rules'}))
    if f.error.ne('').all():raise RuntimeError('All eligibility calls raised exceptions')
if __name__=='__main__':main()

"""v6.4 prospective dependence prediction using baseline-only blocked cross-fitting.
Four models only: OpenDSM requires a different sufficiency-compliant design.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.baseline import predict
from src.multimodel import advanced

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    meters=pd.read_csv(d/'electricity.csv');weather=pd.read_csv(d/'weather.csv')
    meters.timestamp=pd.to_datetime(meters.timestamp);weather.timestamp=pd.to_datetime(weather.timestamp)
    weather.airTemperature=pd.to_numeric(weather.airTemperature,errors='coerce')
    cohort=pd.read_csv(d/'frozen/opendsm_status.csv').query("status=='success'")
    assert cohort.building_id.is_unique
    rows=[];status=[]
    for m in cohort.itertuples():
        try:
            y=meters[['timestamp',m.building_id]].rename(columns={m.building_id:'load'}).merge(weather.loc[weather.site_id.eq(m.site_id),['timestamp','airTemperature']],on='timestamp',validate='one_to_one')
            y.load=pd.to_numeric(y.load,errors='coerce')
            y=y[y.timestamp.dt.year.eq(2016)&np.isfinite(y.load)&y.load.gt(0)&y.airTemperature.between(-90,60)].sort_values('timestamp')
            res=[]
            # Leave one calendar quarter out, purge seven days on either side.
            # This is retrospective baseline-only cross-fitting, not a rolling-origin forecast.
            for quarter in range(1,5):
                start=pd.Timestamp(2016,3*quarter-2,1);end=start+pd.DateOffset(months=3)
                te=y[y.timestamp.ge(start)&y.timestamp.lt(end)]
                tr=y[y.timestamp.lt(start-pd.Timedelta(days=7))|y.timestamp.ge(end+pd.Timedelta(days=7))]
                if len(tr)<5000 or len(te)<1500:raise ValueError(f'Insufficient support Q{quarter}')
                for model,pr in {**predict(tr,te),**advanced(tr,te)}.items():
                    e=np.asarray(pr)-te.load.to_numpy()
                    if not np.isfinite(e).all():raise ValueError('Nonfinite residual')
                    q=pd.DataFrame({'day':te.timestamp.dt.normalize(),'residual':e}).groupby('day').residual.agg(['sum','count']).reset_index()
                    res.append(q[q['count'].eq(24)].rename(columns={'sum':'residual'}).drop(columns='count').assign(building_id=m.building_id,site_id=m.site_id,model=model,quarter=quarter))
            rows.extend(res);status.append(dict(building_id=m.building_id,site_id=m.site_id,success=True,error=''))
        except Exception as exc:status.append(dict(building_id=m.building_id,site_id=m.site_id,success=False,error=str(exc)))
    s=pd.DataFrame(status);s.to_csv(o/'baseline_cv_status.csv',index=False)
    print(s.groupby(['success','error']).size().to_string())
    if not rows:raise RuntimeError('No complete cross-fitted buildings')
    f=pd.concat(rows,ignore_index=True)
    assert not f.duplicated(['building_id','model','day']).any()
    f.to_csv(o/'baseline_cv_daily.csv.gz',index=False)
    print('Successful buildings',f.building_id.nunique(),'sites',f.site_id.nunique(),'records',len(f))
if __name__=='__main__':main()

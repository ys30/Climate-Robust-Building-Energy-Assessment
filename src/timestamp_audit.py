"""Compare clock conventions using weather data alone; never select by test load error."""
import argparse,json
from pathlib import Path
from datetime import timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

def clock_candidates(index,tz):
    idx=pd.DatetimeIndex(index)
    zone=ZoneInfo(tz)
    offsets=[x.utcoffset()-x.dst() for x in [pd.Timestamp('2016-01-15',tz=zone),pd.Timestamp('2016-07-15',tz=zone),pd.Timestamp('2017-01-15',tz=zone),pd.Timestamp('2017-07-15',tz=zone)]]
    if len(set(offsets))!=1:raise ValueError('Standard offset changes')
    return {'fixed_standard':idx.tz_localize(timezone(offsets[0])).tz_convert('UTC'),'civil':idx.tz_localize(tz,ambiguous='NaT',nonexistent='NaT').tz_convert('UTC')}

def compare(local,utc,tz):
    local=local.copy();utc=utc.copy()
    idx=pd.DatetimeIndex(pd.to_datetime(local.timestamp))
    uidx=pd.to_datetime(utc.timestamp,utc=True)
    if uidx.duplicated().any():raise ValueError('Duplicate UTC weather keys')
    u=pd.Series(pd.to_numeric(utc.airTemperature,errors='coerce').to_numpy(),index=uidx)
    x=pd.to_numeric(local.airTemperature,errors='coerce').to_numpy()
    rows=[]
    for name,keys in clock_candidates(idx,tz).items():
        y=u.reindex(keys).to_numpy()
        for year in [2016,2017]:
            mask=idx.year==year
            good=mask&np.isfinite(x)&np.isfinite(y)
            diff=x[good]-y[good]
            rows.append(dict(policy=name,year=year,local_rows=int(mask.sum()),unresolved=int((mask&keys.isna()).sum()),matched=int(good.sum()),exact_fraction=float(np.mean(np.abs(diff)<1e-6)) if len(diff) else np.nan,mae=float(np.mean(np.abs(diff))) if len(diff) else np.nan))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    meta=pd.read_csv(d/'metadata.csv');local=pd.read_csv(d/'weather.csv');utc=pd.read_csv(d/'weather_UTC.csv');meters=pd.read_csv(d/'electricity.csv',usecols=['timestamp'])
    idx=pd.DatetimeIndex(pd.to_datetime(meters.timestamp));rows=[];status=[]
    for site,g in meta.groupby('site_id'):
        tzs=g.timezone.dropna().unique()
        try:
            if len(tzs)!=1:raise ValueError(f'Expected one timezone, found {tzs}')
            tz=str(tzs[0]);l=local[local.site_id.eq(site)];u=utc[utc.site_id.eq(site)]
            if l.empty or u.empty:raise ValueError('Missing weather site')
            for row in compare(l,u,tz):rows.append(dict(site_id=site,timezone=tz,**row))
            keys=clock_candidates(idx,tz)
            status.append(dict(site_id=site,timezone=tz,status='audited',meter_civil_unresolved=int(keys['civil'].isna().sum()),meter_fixed_duplicates=int(keys['fixed_standard'].duplicated().sum()),local_weather_duplicate_labels=int(l.timestamp.duplicated().sum()),error=''))
        except Exception as exc:status.append(dict(site_id=site,timezone=str(tzs),status='unresolved',error=str(exc)))
    f=pd.DataFrame(rows);s=pd.DataFrame(status);f.to_csv(o/'clock_comparison.csv',index=False);s.to_csv(o/'clock_status.csv',index=False)
    q=pd.read_csv(d/'sufficiency_buildings.csv')
    paired=q.pivot(index='building_id',columns='policy',values='passed')
    print(json.dumps(dict(audited_sites=int(s.status.eq('audited').sum()),unresolved_sites=int(s.status.ne('audited').sum()),zero_policy_disagreement=int((paired.positive_only!=paired.nonnegative).sum()),note='Weather label comparison only; meter clock convention not established by matching weather files. No test load optimization.')))
    print(s.to_string(index=False));print(f.to_string(index=False))
    if f.empty:raise RuntimeError('No clock comparisons completed')
if __name__=='__main__':main()

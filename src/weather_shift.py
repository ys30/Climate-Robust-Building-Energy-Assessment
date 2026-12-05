"""E0-W: site-level weather diagnostics; no outcome data used."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

def diagnose(df):
    df = df[['site_id','timestamp','airTemperature']].copy()
    df['timestamp'] = pd.to_datetime(df.timestamp, errors='raise')
    df['airTemperature'] = pd.to_numeric(df.airTemperature, errors='coerce')
    df.loc[~df.airTemperature.between(-90,60),'airTemperature'] = np.nan
    rows=[]
    for site,g in df.groupby('site_id'):
        if g.timestamp.duplicated().any():
            raise ValueError(f'Duplicate timestamps: {site}; audit required')
        a=g.loc[g.timestamp.dt.year.eq(2016),'airTemperature'].dropna().to_numpy()
        b=g.loc[g.timestamp.dt.year.eq(2017),'airTemperature'].dropna().to_numpy()
        row=dict(site_id=site,n2016=len(a),n2017=len(b),coverage2016=len(a)/8784,coverage2017=len(b)/8760)
        row['eligible']=min(row['coverage2016'],row['coverage2017'])>=.9
        if len(a) and len(b):
            lo,hi=a.min(),a.max(); span=hi-lo
            row.update(train_min_c=lo,train_max_c=hi,outside_support=float(np.mean((b<lo)|(b>hi))),outside_expanded_support=float(np.mean((b<lo-.1*span)|(b>hi+.1*span))),wasserstein_c=wasserstein_distance(a,b),mean_delta_c=float(b.mean()-a.mean()))
            for q in [.01,.05,.5,.95,.99]:
                row[f'q{round(q*100):02d}_delta_c']=float(np.quantile(b,q)-np.quantile(a,q))
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='data/weather.csv'); p.add_argument('--output',default='results'); args=p.parse_args()
    path=Path(args.input); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    result=diagnose(pd.read_csv(path)); result.to_csv(out/'site_weather_shift.csv',index=False)
    eligible=result[result.eligible]
    summary={'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'n_sites':len(result),'eligible_sites':len(eligible),'n_sites_outside_expanded_support_over_1pct':int((eligible.get('outside_expanded_support',pd.Series(dtype=float))>.01).sum()),'status':'diagnostic_only_not_causal','threshold_note':'90% completeness and 1% exposure are provisional research thresholds; expanded range is not a compliance determination.'}
    (out/'weather_audit.json').write_text(json.dumps(summary,indent=2)); print(result.to_string(index=False)); print(summary)
if __name__=='__main__': main()

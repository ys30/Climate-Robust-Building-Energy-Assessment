"""Outcome-blind eligibility plus retrospective reporting-period completeness."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

def audit(meta,meters,weather):
    required={'building_id','site_id','timezone'}
    if not required.issubset(meta.columns): raise ValueError(f'Missing metadata: {required-set(meta.columns)}')
    if meta.building_id.duplicated().any(): raise ValueError('Duplicate building IDs')
    if 'timestamp' not in meters.columns: raise ValueError('Expected wide meter CSV with timestamp')
    ts=pd.to_datetime(meters.timestamp,errors='raise')
    if ts.duplicated().any(): raise ValueError('Duplicate meter timestamps')
    if not (ts==ts.dt.floor('h')).all(): raise ValueError('Nonhourly timestamps')
    w=weather.copy(); w['timestamp']=pd.to_datetime(w.timestamp,errors='raise')
    if w.duplicated(['site_id','timestamp']).any(): raise ValueError('Duplicate weather keys')
    w['airTemperature']=pd.to_numeric(w.airTemperature,errors='coerce')
    valid=w.airTemperature.between(-90,60)
    sites={s:set(g.timestamp) for s,g in w[valid].groupby('site_id')}
    rows=[]
    for m in meta.to_dict('records'):
        b=m['building_id']; s=m['site_id']
        row={'building_id':b,'site_id':s,'timezone':m['timezone'],'meter_present':b in meters.columns}
        for field in ['primaryspaceusage','sqm','primary_use','floor_area']:
            if field in m: row[field]=m[field]
        if b not in meters.columns:
            row.update(train_eligible=False,report_available=False,reason='no_electricity_column'); rows.append(row); continue
        y=pd.to_numeric(meters[b],errors='coerce')
        for year,expected in [(2016,8784),(2017,8760)]:
            mask=ts.dt.year.eq(year); z=y[mask]; temp=ts[mask].isin(sites.get(s,set()))
            valid_load=z.notna() & np.isfinite(z) & z.ge(0)
            row.update({f'coverage_{year}':float(valid_load.sum()/expected),f'joint_coverage_{year}':float((valid_load & temp).sum()/expected),f'negative_{year}':int(z.lt(0).sum()),f'zero_{year}':int(z.eq(0).sum()),f'positive_{year}':int(z.gt(0).sum())})
        row['train_eligible']=bool(row['joint_coverage_2016']>=.9 and row['positive_2016']>0)
        row['report_available']=bool(row['joint_coverage_2017']>=.9)
        row['reason']='eligible_training' if row['train_eligible'] else 'training_coverage_or_no_positive_load'
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--output',default='results'); a=p.parse_args()
    d=Path(a.data); o=Path(a.output); o.mkdir(parents=True,exist_ok=True)
    paths=[d/n for n in ['metadata.csv','electricity.csv','weather.csv']]
    result=audit(*(pd.read_csv(p) for p in paths))
    result.to_csv(o/'building_audit.csv',index=False)
    result['evaluation_available']=result.train_eligible & result.report_available
    result.groupby('site_id',dropna=False).agg(buildings=('building_id','size'),meters=('meter_present','sum'),training_eligible=('train_eligible','sum'),evaluation_available=('evaluation_available','sum')).to_csv(o/'site_building_counts.csv')
    manifest={'metadata_buildings':len(result),'meter_columns_matched':int(result.meter_present.sum()),'training_eligible':int(result.train_eligible.sum()),'evaluation_available':int(result.evaluation_available.sum()),'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'note':'90% threshold is provisional; exact local timestamp matching only; units and UTC alignment not yet certified; no imputation or error-based selection.'}
    (o/'building_audit.json').write_text(json.dumps(manifest,indent=2)); print(manifest)
if __name__=='__main__': main()

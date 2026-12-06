"""Audit actual time labels and county weather before any cross-year fit."""
import argparse,json,hashlib,io,urllib.request,urllib.parse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from src.comstock_inventory import BASE,ROOT
LOAD='out.electricity.total.energy_consumption'
COUNTY='in.as_simulated_nhgis_county_gisjoin'
def download(key):
    with urllib.request.urlopen(BASE+urllib.parse.quote(key,safe='/='),timeout=90) as f:return f.read()
def weather_key(year,county):
    if not isinstance(county,str) or not __import__('re').fullmatch(r'G[0-9]{7}',county):raise ValueError('Invalid county GISJOIN')
    return ROOT+f'comstock_amy{year}_release_2/weather/amy{year}/'+county+('_2018' if year==2018 else '')+'.csv'
def clock_summary(t):
    t=pd.to_datetime(t,errors='raise')
    if t.isna().any():raise ValueError('Missing timestamp')
    dif=t.sort_values().diff().dropna().dt.total_seconds()
    return dict(rows=len(t),first=str(t.min()),last=str(t.max()),duplicates=int(t.duplicated().sum()),years=','.join(map(str,sorted(t.dt.year.unique()))),feb29=int(((t.dt.month==2)&(t.dt.day==29)).sum()),steps=json.dumps(dif.value_counts().head(6).to_dict()),timezone=str(t.dt.tz))
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    sample=pd.read_csv(d/'weather_pilot_candidates.csv')
    pairs=pd.read_csv(d/'comstock_candidate_pairs.csv')
    sample=sample.merge(pairs,on=['state','building_id'],validate='one_to_one')
    if not sample[COUNTY+'_2012'].eq(sample[COUNTY+'_2018']).all():raise ValueError('County mismatch')
    jobs=sorted({(year,c) for year in [2012,2018] for c in sample[COUNTY+'_2012']})
    def read_weather(job):
        year,c=job;key=weather_key(year,c)
        try:
            raw=download(key);f=pd.read_csv(io.BytesIO(raw))
            return dict(year=year,county=c,key=key,sha256=hashlib.sha256(raw).hexdigest(),rows=len(f),columns=json.dumps(list(f.columns)),first=json.dumps(f.head(2).astype(str).to_dict('records')),last=json.dumps(f.tail(2).astype(str).to_dict('records')),error='')
        except Exception as e:return dict(year=year,county=c,key=key,error=str(e))
    with ThreadPoolExecutor(max_workers=8) as pool:w=list(pool.map(read_weather,jobs))
    pd.DataFrame(w).to_csv(o/'weather_schema.csv',index=False)
    for year in [2012,2018]:
        good=[x for x in w if x['year']==year and not x['error']]
        print('Weather',year,'successful',len(good),'example',json.dumps(good[0]) if good else None,flush=True)
    def read_load(job):
        year,row=job;key=getattr(row,f'key_{year}')
        try:
            raw=download(key);f=pq.read_table(io.BytesIO(raw),columns=['bldg_id','timestamp',LOAD]).to_pandas()
            if not f.bldg_id.eq(row.building_id).all():raise ValueError('Parquet ID mismatch')
            x=f[LOAD].to_numpy(float)
            return dict(year=year,building_id=row.building_id,state=row.state,key=key,sha256=hashlib.sha256(raw).hexdigest(),**clock_summary(f.timestamp),missing_load=int((~np.isfinite(x)).sum()),negative_load=int((x<0).sum()),error='')
        except Exception as e:return dict(year=year,building_id=row.building_id,state=row.state,key=key,error=str(e))
    with ThreadPoolExecutor(max_workers=6) as pool:b=list(pool.map(read_load,[(y,row) for y in [2012,2018] for row in sample.itertuples(index=False)]))
    z=pd.DataFrame(b);z.to_csv(o/'load_clock_audit.csv',index=False)
    good=z[z.error.eq('')]
    cols=['year','rows','first','last','duplicates','feb29','steps','timezone']
    if len(good):print(good.groupby(cols,dropna=False).size().to_string())
    print(json.dumps(dict(buildings=len(sample),weather_files=len(w),weather_ok=sum(not x['error'] for x in w),load_files=len(b),load_ok=len(good),note='County weather candidate mapping; raw clock and schema audit only. No assumed offset, resampling or causal attribution.')))
    if not len(good) or not all(any(x['year']==y and not x['error'] for x in w) for y in [2012,2018]):raise RuntimeError('Missing usable input assets')
if __name__=='__main__':main()

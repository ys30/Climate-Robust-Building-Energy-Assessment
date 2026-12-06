"""Bounded public Parquet schema and metadata candidate audit, no outcome selection."""
import argparse,json,urllib.parse,urllib.request
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import fsspec
from src.comstock_inventory import BASE

def inspect(key):
    url=BASE+urllib.parse.quote(key,safe='/=')
    with fsspec.open(url,'rb',block_size=262144) as f:
        p=pq.ParquetFile(f)
        return dict(key=key,rows=p.metadata.num_rows,columns=p.schema_arrow.names,types={v.name:str(v.type) for v in p.schema_arrow})

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    pairs=pd.read_csv(d/'comstock_candidate_pairs.csv')
    meta=pd.read_csv(d/'comstock_metadata_inventory.csv')
    print(meta[['year','key','size']].head(25).to_string(index=False))
    # Sample two candidates per state using fixed seed, before inspecting outcomes.
    chosen=pairs.groupby('state',group_keys=False).sample(n=2,random_state=42).sort_values(['state','building_id'])
    chosen.to_csv(o/'schema_sample.csv',index=False)
    records=[];errors=[]
    for year in [2012,2018]:
        keys=meta.loc[meta.year.eq(year),'key'].drop_duplicates()
        # Inspect baseline metadata candidates, not upgrade outputs.
        candidates=[k for k in keys if 'metadata_and_annual_results/' in k and k.endswith('.parquet') and ('upgrade=0/' in k or '/0.' in k or 'upgrade0' in k or 'baseline' in k.lower())]
        print('metadata candidates',year,candidates[:20])
        for key in candidates[:4]:
            try:records.append(dict(year=year,kind='metadata',**inspect(key)))
            except Exception as e:errors.append(dict(year=year,key=key,error=str(e)))
        for row in chosen.itertuples():
            key=getattr(row,f'key_{year}')
            try:records.append(dict(year=year,kind='timeseries',state=row.state,building_id=int(row.building_id),**inspect(key)))
            except Exception as e:errors.append(dict(year=year,key=key,error=str(e)))
    (o/'schemas.json').write_text(json.dumps(records,indent=2))
    pd.DataFrame(errors,columns=['year','key','error']).to_csv(o/'schema_errors.csv',index=False)
    for year in [2012,2018]:
        for kind in ['metadata','timeseries']:
            z=[x for x in records if x['year']==year and x['kind']==kind]
            print(year,kind,len(z))
            if z:print(json.dumps(z[0]))
    print(json.dumps(dict(inspected=len(records),errors=len(errors),note='Schema inspection only; no building attribute equivalence or weather-only attribution established.')))
    if not all(any(x['kind']=='timeseries' and x['year']==y for x in records) for y in [2012,2018]):raise RuntimeError('Missing time series schema')
if __name__=='__main__':main()

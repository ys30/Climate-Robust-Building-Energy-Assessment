"""Public OEDI inventory and paired candidate audit; no causal claims from IDs."""
import argparse,json,urllib.request,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path
import re
import pandas as pd
BASE='https://oedi-data-lake.s3.amazonaws.com/'
ROOT='nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2025/'
YEARS=[2012,2018]
STATES=['AZ','CA','CO','FL','IL','NY','TX','WA']
def list_keys(prefix,limit=1000,max_pages=1):
    keys=[];token=None
    for _ in range(max_pages):
        q={'list-type':'2','prefix':prefix,'max-keys':str(limit)}
        if token:q['continuation-token']=token
        with urllib.request.urlopen(BASE+'?'+urllib.parse.urlencode(q),timeout=90) as r:
            root=ET.fromstring(r.read())
        keys.extend((x.findtext('{*}Key'),int(x.findtext('{*}Size'))) for x in root.findall('{*}Contents'))
        token=root.findtext('{*}NextContinuationToken')
        if not token:break
    return keys,bool(token)
def building_id(key):
    m=re.search(r'/([0-9]+)-0\.parquet$',key)
    return int(m.group(1)) if m else None
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='results');a=p.parse_args()
    o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    inv=[];status=[];pairs=[];meta=[]
    for year in YEARS:
        prefix=ROOT+f'comstock_amy{year}_release_2/'
        for folder in ['metadata_and_annual_results/','metadata_and_annual_results_aggregates/','']:
            try:
                keys,truncated=list_keys(prefix+folder,limit=100)
                meta.extend(dict(year=year,key=k,size=s) for k,s in keys)
                status.append(dict(year=year,scope=folder or 'root',objects=len(keys),truncated=truncated,error=''))
            except Exception as e:status.append(dict(year=year,scope=folder or 'root',objects=0,truncated=False,error=str(e)))
        for state in STATES:
            prefix2=prefix+f'timeseries_individual_buildings/by_state/upgrade=0/state={state}/'
            try:
                keys,truncated=list_keys(prefix2,limit=1000,max_pages=2)
                for k,s in keys:
                    b=building_id(k)
                    if b is not None:inv.append(dict(year=year,state=state,building_id=b,key=k,size=s))
                status.append(dict(year=year,scope=state,objects=len(keys),truncated=truncated,error=''))
            except Exception as e:status.append(dict(year=year,scope=state,objects=0,truncated=False,error=str(e)))
    f=pd.DataFrame(inv,columns=['year','state','building_id','key','size'])
    f.to_csv(o/'comstock_inventory.csv',index=False)
    pd.DataFrame(meta,columns=['year','key','size']).drop_duplicates().to_csv(o/'comstock_metadata_inventory.csv',index=False)
    pd.DataFrame(status).to_csv(o/'comstock_inventory_status.csv',index=False)
    left=f[f.year.eq(2012)].drop(columns='year');right=f[f.year.eq(2018)].drop(columns='year')
    paired=left.merge(right,on=['state','building_id'],suffixes=('_2012','_2018'),validate='one_to_one')
    paired.to_csv(o/'comstock_candidate_pairs.csv',index=False)
    print(pd.DataFrame(status).to_string(index=False));print(paired.groupby('state').size().to_string())
    summary=dict(objects=len(f),candidate_pairs=len(paired),states=int(paired.state.nunique()),note='Bounded prefix listing, not representative sample; identical IDs are candidates only; no weather-only equivalence established.')
    print(json.dumps(summary));(o/'comstock_inventory_summary.json').write_text(json.dumps(summary,indent=2))
    if paired.empty:raise RuntimeError('No candidate ID pairs; inspect object prefixes and errors')
if __name__=='__main__':main()

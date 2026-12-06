"""Discover weather provenance and inspect strict metadata cohort without guessing station mapping."""
import argparse,json,urllib.request,urllib.parse
from pathlib import Path
import pandas as pd
from src.comstock_inventory import BASE,ROOT,list_keys
from src.comstock_raw_probe import prefixes

def get_text(key,max_bytes=5000000):
    with urllib.request.urlopen(BASE+urllib.parse.quote(key,safe='/='),timeout=90) as r:
        payload=r.read(max_bytes+1)
    if len(payload)>max_bytes:raise ValueError('Document exceeds bounded read')
    return payload.decode('utf-8-sig',errors='replace')

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(d/'metadata_pair_detail.csv.gz')
    eligible=f[f.n_different.eq(0)&f.n_missing.eq(0)].copy()
    eligible.to_csv(o/'strict_candidates.csv',index=False)
    if eligible.duplicated(['state','building_id']).any():raise ValueError('Duplicate strict candidates')
    geo=[c for c in eligible if 'as_simulated' in c and c.endswith('_2012')]
    print('Strict candidates',len(eligible),'geographic fields',geo)
    for c in geo:print(c,eligible[c].nunique(),eligible[c].value_counts().head(12).to_dict())
    # State cap, no selection on consumption or prediction performance.
    sample=eligible.groupby('state',group_keys=False).sample(frac=1,random_state=42).groupby('state').head(10)
    sample.to_csv(o/'weather_pilot_candidates.csv',index=False)
    records=[];objects=[];errors=[]
    for year in [2012,2018]:
        root=ROOT+f'comstock_amy{year}_release_2/'
        for name in ['README.md','data_dictionary.tsv','manifest.json']:
            try:
                txt=get_text(root+name);(o/f'{year}_{name}').write_text(txt)
                lines=[line[:600] for line in txt.splitlines() if any(k in line.lower() for k in ['weather','epw','station','as_simulated','calendar','timestamp','leap','timezone'])]
                print(year,name,'relevant lines',len(lines));print('\n'.join(lines[:35]))
            except Exception as e:errors.append(dict(year=year,scope=name,error=str(e)))
        for scope in ['weather/','geographic_information/','building_energy_models/']:
            try:
                pp,kk=prefixes(root+scope);records.append(dict(year=year,scope=scope,prefixes=pp,keys=kk[:30]))
                print(json.dumps(records[-1]))
                keys,truncated=list_keys(root+scope,limit=1000,max_pages=2)
                objects.extend(dict(year=year,scope=scope,key=k,size=s,truncated=truncated) for k,s in keys)
                print(year,scope,'objects',len(keys),'truncated',truncated,'examples',keys[:8])
            except Exception as e:errors.append(dict(year=year,scope=scope,error=str(e)))
    (o/'weather_layout.json').write_text(json.dumps(records,indent=2))
    pd.DataFrame(objects,columns=['year','scope','key','size','truncated']).to_csv(o/'weather_object_inventory.csv',index=False)
    pd.DataFrame(errors,columns=['year','scope','error']).to_csv(o/'weather_probe_errors.csv',index=False)
    print(json.dumps(dict(strict_candidates=len(eligible),pilot_candidates=len(sample),objects=len(objects),errors=len(errors),note='Directory discovery only; exact simulation weather linkage not certified.')))
    if not all(any(x['year']==y and x['scope']=='weather/' for x in objects) for y in [2012,2018]):raise RuntimeError('Weather objects missing in one or both years')
if __name__=='__main__':main()

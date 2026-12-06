"""Read baseline county metadata and compare reported input attributes, not outcomes."""
import argparse,json,re,io,gzip,tarfile,urllib.parse,urllib.request,xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from src.comstock_inventory import BASE,ROOT,YEARS,STATES
def counties(prefix):
    q={'list-type':'2','prefix':prefix,'delimiter':'/','max-keys':'1000'}
    out=[]
    while True:
        with urllib.request.urlopen(BASE+'?'+urllib.parse.urlencode(q),timeout=60) as r:
            root=ET.fromstring(r.read())
        out.extend(x.findtext('{*}Prefix') for x in root.findall('{*}CommonPrefixes'))
        token=root.findtext('{*}NextContinuationToken')
        if not token:return out
        q['continuation-token']=token
def read_archive(payload,expected):
    raw=gzip.decompress(payload)
    # The .csv.gz object is actually a gzip-compressed tar archive.
    if raw[257:262]==b'ustar':
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as tar:
            members=[m for m in tar.getmembers() if m.isfile() and Path(m.name).name==expected]
            if len(members)!=1:raise ValueError('Expected exactly one named CSV member')
            return pd.read_csv(tar.extractfile(members[0]),low_memory=False)
    return pd.read_csv(io.BytesIO(raw),low_memory=False)

def read_state(year,state,ids):
    prefix=ROOT+f'comstock_amy{year}_release_2/metadata_and_annual_results/by_state_and_county/basic/csv/state={state}/'
    dirs=counties(prefix)
    def fetch(d):
        county=d.rstrip('/').split('county=')[-1]
        key=d+f'{state}_{county}_upgrade0_basic.csv.gz'
        try:
            with urllib.request.urlopen(BASE+urllib.parse.quote(key,safe='/='),timeout=120) as response:
                f=read_archive(response.read(),key.rsplit('/',1)[-1].removesuffix('.gz'))
            total=len(f)
            header=str(f.columns[0])
            expected=key.rsplit('/',1)[-1].removesuffix('.gz')
            f=normalize_id(f)
            if 'upgrade' not in f or not pd.to_numeric(f.upgrade,errors='raise').eq(0).all():
                raise ValueError('Non-baseline or missing upgrade field')
            f=f[f.building_id.isin(ids)].copy()
            f=f[['building_id']+[c for c in f if c.startswith('in.')]]
            f['_source_county']=county
            return f,dict(year=year,state=state,key=key,rows=total,candidate_rows=len(f),first_header=header,error='')
        except Exception as e:return None,dict(year=year,state=state,key=key,rows=0,error=str(e))
    with ThreadPoolExecutor(max_workers=12) as pool: results=list(pool.map(fetch,dirs))
    frames=[f for f,_ in results if f is not None]
    return (pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()),[s for _,s in results]
def normalize_id(f):
    if not len(f.columns):raise ValueError('Metadata frame empty; inspect download status')
    f=f.copy()
    aliases={'bldgid','buildingid','building','inbldgid','inbuildingid','inbuilding','buildingidentifier','bldgidentifier'}
    hits=[c for c in f.columns if re.sub(r'[^a-z0-9]','',str(c).lower()) in aliases]
    if len(hits)!=1:raise ValueError(f'Expected one explicit building ID field, found {hits}; headers={list(f.columns)[:60]}')
    values=pd.to_numeric(f[hits[0]],errors='raise')
    if values.isna().any() or not np.isfinite(values).all() or not values.eq(np.floor(values)).all():raise ValueError('Invalid building IDs')
    f=f.rename(columns={hits[0]:'building_id'})
    f['building_id']=values.astype('int64')
    return f

def compare(a,b,ids):
    # Only in.* reported input columns and source county; never energy outcomes.
    a=normalize_id(a);b=normalize_id(b);idcol='building_id'
    a=a[a[idcol].isin(ids)].set_index(idcol);b=b[b[idcol].isin(ids)].set_index(idcol)
    # Compare invariant simulated attributes, not geographic allocation fields.
    allocation={'in.county_name','in.state','in.state_name','in.nhgis_county_gisjoin','in.nhgis_puma_gisjoin','in.nhgis_state_gisjoin','in.nhgis_tract_gisjoin','in.ashrae_iecc_climate_zone_2006','in.building_america_climate_zone','_source_county'}
    a=a.drop(columns=list(allocation),errors='ignore');b=b.drop(columns=list(allocation),errors='ignore')
    def collapse(x):
        counts=x.groupby(level=0).nunique(dropna=False)
        bad=counts.index[counts.gt(1).any(axis=1)]
        return x[~x.index.isin(bad)].loc[lambda z:~z.index.duplicated()],set(bad)
    a,ba=collapse(a);b,bb=collapse(b)
    ambiguous=ba|bb
    a=a[~a.index.isin(ambiguous)];b=b[~b.index.isin(ambiguous)]
    print('Conflicting simulated attribute IDs excluded',len(ambiguous),flush=True)
    fields=sorted(set(c for c in a if c.startswith('in.') or c=='_source_county') & set(b))
    common=a.index.intersection(b.index)
    rows=[]
    for c in fields:
        x=a.loc[common,c];y=b.loc[common,c]
        observed=x.notna()&y.notna()
        same=x.eq(y)&observed
        rows.append(dict(field=c,matched=int(same.sum()),different=int((observed&~same).sum()),missing=int((~observed).sum())))
    detail=pd.DataFrame(index=common)
    for c in fields:
        x=a.loc[common,c];y=b.loc[common,c]
        detail[c]=np.where(x.isna()|y.isna(),'missing',np.where(x.eq(y),'same','different'))
    detail['n_different']=detail[fields].eq('different').sum(axis=1)
    detail['n_missing']=detail[fields].eq('missing').sum(axis=1)
    for col in ['in.as_simulated_nhgis_county_gisjoin','in.as_simulated_nhgis_tract_gisjoin','in.as_simulated_state_name']:
        if col in fields:
            detail[col+'_2012']=a.loc[common,col]
            detail[col+'_2018']=b.loc[common,col]
    return rows,detail.reset_index(),fields
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    pairs=pd.read_csv(d/'comstock_candidate_pairs.csv')
    audit=[];fields=[];detail=[];status=[];schemas={}
    for state in STATES:
        frames={}
        ids=set(pairs.loc[pairs.state.eq(state),'building_id'])
        for year in YEARS:
            f,s=read_state(year,state,ids);frames[year]=f;status.extend(s);schemas[f'{year}_{state}']=list(f.columns)
            print(year,state,'rows',len(f),'files',len(s),'errors',sum(bool(v['error']) for v in s),'headers',list(f.columns)[:60],flush=True)
            if s and f.empty:print('sample download errors',[v['error'] for v in s[:3]],flush=True)
        ids=pairs.loc[pairs.state.eq(state),'building_id']
        try:
            rows,dd,cols=compare(frames[2012],frames[2018],ids)
            detail.append(dd.assign(state=state));fields.extend(dict(state=state,**r) for r in rows)
            audit.append(dict(state=state,candidates=len(ids),metadata_pairs=len(dd),shared_input_fields=len(cols),all_observed_equal=int(((dd.n_different==0)&(dd.n_missing==0)).sum()) if any(c.startswith('in.') for c in cols) else 0,error=''))
        except Exception as e:audit.append(dict(state=state,candidates=len(ids),metadata_pairs=0,error=str(e)))
        print(audit[-1],flush=True)
    pd.DataFrame(status).to_csv(o/'metadata_download_status.csv',index=False)
    pd.DataFrame(audit).to_csv(o/'metadata_pair_summary.csv',index=False)
    pd.DataFrame(fields).to_csv(o/'metadata_field_comparison.csv',index=False)
    if detail:pd.concat(detail,ignore_index=True).to_csv(o/'metadata_pair_detail.csv.gz',index=False,compression='gzip')
    (o/'metadata_schemas.json').write_text(json.dumps(schemas,indent=2))
    print(pd.DataFrame(audit).to_string(index=False))
    if not detail or not sum(len(x) for x in detail):raise RuntimeError('No metadata pairs')
if __name__=='__main__':main()

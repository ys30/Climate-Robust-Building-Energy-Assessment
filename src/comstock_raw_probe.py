"""Inspect raw county CSV records and independently discover metadata layouts."""
import csv,gzip,io,json,urllib.request,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path
from src.comstock_inventory import BASE,ROOT
def prefixes(prefix):
    q={'list-type':'2','prefix':prefix,'delimiter':'/','max-keys':'1000'}
    with urllib.request.urlopen(BASE+'?'+urllib.parse.urlencode(q),timeout=60) as r:
        root=ET.fromstring(r.read())
    return [x.findtext('{*}Prefix') for x in root.findall('{*}CommonPrefixes')],[x.findtext('{*}Key') for x in root.findall('{*}Contents')]
def main():
    o=Path('results');o.mkdir(exist_ok=True);records=[]
    for year in [2012,2018]:
        root=ROOT+f'comstock_amy{year}_release_2/'
        scopes=['','metadata_and_annual_results/','metadata_and_annual_results/by_state_and_county/','metadata_and_annual_results/by_state/','metadata_and_annual_results/by_state_and_county/basic/']
        for scope in scopes:
            try:
                p,k=prefixes(root+scope);record=dict(year=year,scope=scope,prefixes=p,keys=k[:40]);records.append(record);print(json.dumps(record),flush=True)
            except Exception as e:records.append(dict(year=year,scope=scope,error=str(e)))
        for county in ['G0400010','G0400130']:
            key=root+f'metadata_and_annual_results/by_state_and_county/basic/csv/state=AZ/county={county}/AZ_{county}_upgrade0_basic.csv.gz'
            try:
                with urllib.request.urlopen(BASE+urllib.parse.quote(key,safe='/='),timeout=60) as resp:
                    with gzip.GzipFile(fileobj=resp) as gz:
                        reader=csv.reader(io.TextIOWrapper(gz,encoding='utf-8-sig'))
                        header=next(reader);rows=[]
                        for i,row in enumerate(reader):
                            if i==20:break
                            rows.append(dict(length=len(row),first_values=row[:8]))
                z=dict(year=year,key=key,header=header,sample=rows);records.append(z);print(json.dumps(z),flush=True)
            except Exception as e:records.append(dict(year=year,key=key,error=str(e)))
    (o/'raw_probe.json').write_text(json.dumps(records,indent=2))
    if not any('sample' in x for x in records):raise RuntimeError('No raw CSV records inspected')
if __name__=='__main__':main()

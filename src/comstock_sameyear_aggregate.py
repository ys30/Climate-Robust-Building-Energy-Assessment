"""Reassemble all same-year shards before defining county portfolios."""
from pathlib import Path
import pandas as pd
from src.comstock_sameyear_scaled import summarize
def main():
    d=Path('shards');o=Path('results');o.mkdir(exist_ok=True)
    def read(name):return pd.concat([pd.read_csv(d/f'sameyear-{i}'/name) for i in range(8)],ignore_index=True)
    s=read('selected.csv');t=read('status.csv');m=read('metrics.csv');f=read('daily.csv.gz');h=read('source_hashes.csv')
    assert not s.building_id.duplicated().any() and not t.building_id.duplicated().any()
    assert set(s.building_id)==set(t.building_id)
    assert set(m.building_id)==set(t.loc[t.success,'building_id'])==set(f.building_id)
    assert m.groupby('building_id').size().eq(8).all()
    assert not f.duplicated(['building_id','split','model','day']).any()
    assert h.groupby('key').sha256.nunique().le(1).all()
    for name,z in [('selected',s),('status',t),('metrics',m),('source_hashes',h.drop_duplicates('key'))]:z.to_csv(o/f'{name}.csv',index=False)
    f.to_csv(o/'daily.csv.gz',index=False)
    print('Selected',len(s),'successful',m.building_id.nunique(),'counties',m.county.nunique())
    print(t.groupby('success').size().to_string())
    print(m.groupby(['split','model']).cvrmse.median().to_string())
    summarize(f,o)
if __name__=='__main__':main()

import numpy as np
import pandas as pd
from src.paired_risk import MODELS,paired,cluster_ci
def test_same_dates_and_identical_risk():
    d=pd.date_range('2017-01-01',periods=120)
    p=pd.DataFrame({(b,m):np.arange(120.)%13 for b in ['a','b'] for m in MODELS},index=d)
    p.loc[d[0],('a',MODELS[2])]=np.nan
    rows=paired(p,pd.Series({'a':10.,'b':10.}))
    assert len(rows)==10
    assert all(r['days']==119 and np.isclose(r['vif_day'],2) for r in rows)
def test_cluster_equal_weight():
    n,v,lo,hi=cluster_ci([1,1,1,2,3],['a','a','a','b','c'])
    assert n==3 and v==2 and lo<=v<=hi

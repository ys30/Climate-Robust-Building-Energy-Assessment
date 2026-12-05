import numpy as np
import pandas as pd
from src.portfolio_pilot import analyze_daily

def test_identical_daily_errors():
    t=pd.date_range('2017-01-01',periods=24*100,freq='h')
    f=pd.concat([pd.DataFrame({'timestamp':t,'building_id':b,'actual':10.,'residual':np.repeat(np.arange(100.)%7,24)}) for b in ['a','b']])
    rows=analyze_daily(f,draws=100)
    assert len(rows)==2
    for r in rows:
        assert np.isclose(r['variance_ratio'],2)
        assert np.isclose(r['mean_pair_correlation'],1)
        assert r['n_contiguous_days']==100

def test_missing_day_not_compressed():
    t=pd.date_range('2017-01-01',periods=24*150,freq='h')
    f=pd.concat([pd.DataFrame({'timestamp':t,'building_id':b,'actual':10.,'residual':np.arange(len(t))%13}) for b in ['a','b']])
    f=f[~((f.building_id=='b')&(f.timestamp.dt.dayofyear==76))]
    rows=analyze_daily(f,draws=20)
    assert rows[0]['n_contiguous_days']==75

import numpy as np
import pandas as pd
from src.calibration import evaluate

def test_calibration_no_future_fit():
    d=pd.date_range('2017-01-01','2017-12-31')
    z=np.sin(np.arange(len(d))/8)
    p=pd.DataFrame({'a':z,'b':z},index=d)
    a=evaluate(p,draws=200)
    p.iloc[181:]+=100
    b=evaluate(p,draws=200)
    assert len(a)==len(b)>0
    assert [(r['lo'],r['hi']) for r in a]==[(r['lo'],r['hi']) for r in b]
    assert all(r['covered']==0 for r in b)

def test_synchronous_wider_identical():
    d=pd.date_range('2017-01-01','2017-12-31')
    z=np.sin(np.arange(len(d))/8)
    p=pd.DataFrame({'a':z,'b':z},index=d)
    r=evaluate(p,draws=2000)
    u1=next(x for x in r if x['method']=='U1_independent_blocks')
    u2=next(x for x in r if x['method']=='U2_synchronous_blocks')
    assert u2['width']>u1['width']

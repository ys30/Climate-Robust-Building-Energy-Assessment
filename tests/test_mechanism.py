import numpy as np
import pandas as pd
from src.mechanism import decompose,residualize

def test_forward_no_test_fit():
    x=np.column_stack([np.ones(10),np.arange(10.)])
    y=2*x[:,1,None]+3
    tr=np.arange(10)<5;te=~tr
    e=residualize(y,x,tr,te,alpha=0)
    assert np.allclose(e,0)
    y[te]+=100
    assert np.allclose(residualize(y,x,tr,te,alpha=0),100)

def test_matched_dates():
    d=pd.date_range('2017-01-01','2017-12-31')
    t=pd.Series(20+np.sin(np.arange(len(d))/30),index=d)
    p=pd.DataFrame({str(i):t*2+i for i in range(5)},index=d)
    rows=decompose(p,t)
    assert len(rows)==4
    assert len({r['test_days'] for r in rows})==1

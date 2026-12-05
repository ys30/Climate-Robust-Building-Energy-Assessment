import numpy as np
import pandas as pd
from src.weather_shift import diagnose
from src.portfolio import variance_decomposition,block_totals

def test_weather():
    d=pd.DataFrame({'site_id':['a']*4,'timestamp':['2016-01-01','2016-01-02','2017-01-01','2017-01-02'],'airTemperature':[0,10,5,15]})
    r=diagnose(d).iloc[0]; assert r.outside_support==.5 and r.wasserstein_c==5 and not r.eligible

def test_covariance():
    z=np.arange(40.); x=np.column_stack([z,z]); assert np.isclose(variance_decomposition(x)['variance_ratio'],2)
    assert np.isclose(variance_decomposition(np.column_stack([z,-z]))['joint_variance'],0)

def test_sync():
    z=np.arange(40.); x=np.column_stack([z,-z]); assert np.allclose(block_totals(x,block=4,draws=20),0)
    assert np.std(block_totals(x,block=4,draws=20,synchronous=False))>0

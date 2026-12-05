import numpy as np
import pandas as pd
from src.baseline import predict,weather_groups

def test_baseline_fixed_training():
    t=pd.date_range('2016-01-01',periods=24*14,freq='h')
    a=pd.DataFrame({'timestamp':t,'airTemperature':20.,'load':10.})
    b=a.copy();b['load']=999.
    for v in predict(a,b).values(): assert np.allclose(v,10.)

def test_weather_group_identical():
    w=pd.DataFrame({'site_id':['a','b'],'timestamp':['2016-01-01']*2,'airTemperature':[10.,10.]})
    g=weather_groups(w);assert g['a']==g['b']

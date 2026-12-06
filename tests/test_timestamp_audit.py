import pandas as pd
from src.timestamp_audit import clock_candidates,compare

def test_dst_candidates():
    i=pd.DatetimeIndex(['2017-03-12 02:00','2017-07-01 12:00','2017-11-05 01:00'])
    c=clock_candidates(i,'America/New_York')
    assert c['civil'].isna().sum()==2
    assert c['fixed_standard'][1].hour==17
    assert c['civil'][1].hour==16

def test_weather_match():
    l=pd.DataFrame({'timestamp':['2017-07-01 12:00'],'airTemperature':[25.]})
    u=pd.DataFrame({'timestamp':['2017-07-01 16:00'],'airTemperature':[25.]})
    rows=compare(l,u,'America/New_York')
    assert next(r for r in rows if r['year']==2017 and r['policy']=='civil')['exact_fraction']==1

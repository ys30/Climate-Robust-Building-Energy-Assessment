import pandas as pd
from src.building_audit import audit

def test_audit_separates_training_and_reporting():
    t=pd.date_range('2016-01-01','2017-12-31 23:00',freq='h')
    meta=pd.DataFrame({'building_id':['a','b'],'site_id':['s','s'],'timezone':['UTC','UTC']})
    meters=pd.DataFrame({'timestamp':t,'a':1.})
    meters.loc[t.year==2017,'a']=float('nan')
    weather=pd.DataFrame({'timestamp':t,'site_id':'s','airTemperature':20.})
    r=audit(meta,meters,weather).set_index('building_id')
    assert r.loc['a','train_eligible'] and not r.loc['a','report_available']
    assert not r.loc['b','meter_present']

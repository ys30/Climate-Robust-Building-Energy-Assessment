import pandas as pd
from src.reliability_screen import evaluate
def test_screen():
    f=pd.DataFrame([dict(level=.9,block=7,method='U2_synchronous',site_id='A',subset='x',model='M0',n=5,start=181,lo=-1,hi=1,error=3,width=2)])
    s=evaluate(f)
    z=s[(s.threshold==.05)&(s.multiplier==1)].iloc[0]
    assert z.retention==1 and z.accepted_bad==1

import pandas as pd
from src.comstock_paired import contrasts
def test_target_pairing():
    x=pd.DataFrame([dict(state='AZ',building_id=1,county='A',policy='literal_clock',test_year=2018,train_year=y,model='M0',cvrmse=v,abs_error=v,signed_error=v,watershed=0,wasserstein_c=v,hours=100) for y,v in [(2018,.1),(2012,.2)]])
    q=contrasts(x)
    assert abs(q.delta_cvrmse.iloc[0]-.1)<1e-10

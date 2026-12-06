import numpy as np
from src.seasonal_calibration import evaluate
def test_future_does_not_change_first_bounds():
    rng=np.random.default_rng(42);x=rng.normal(size=(5,365,2))
    a=evaluate(x,draws=100)
    x[:,181:]+=100
    b=evaluate(x,draws=100)
    first=lambda r:[(z['lo'],z['hi']) for z in r if z['start']==181]
    assert first(a) and first(a)==first(b)

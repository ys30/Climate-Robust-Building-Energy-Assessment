import numpy as np
from src.cross_dataset import holm
def test_holm():
    assert np.allclose(holm([.04,.01,.03]),[.06,.03,.06])

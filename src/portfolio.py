"""Paired block-resampling comparison for aligned complete residual panels."""
import numpy as np

def variance_decomposition(residuals):
    x=np.asarray(residuals,dtype=float)
    if x.ndim!=2 or min(x.shape)<2 or not np.isfinite(x).all(): raise ValueError('Need finite time x building matrix')
    c=np.cov(x,rowvar=False,ddof=1)
    independent=float(np.trace(c)); total=float(c.sum())
    return {'independent_variance':independent,'joint_variance':total,'cross_covariance':total-independent,'variance_ratio':total/independent if independent>0 else np.nan}

def block_totals(residuals,block=168,draws=1000,horizon=None,seed=42,synchronous=True):
    x=np.asarray(residuals,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError('Need finite aligned panel')
    t,n=x.shape; horizon=t if horizon is None else horizon
    if not 1<=block<=t or draws<1 or horizon<1 or n<1: raise ValueError('Invalid dimensions')
    rng=np.random.default_rng(seed); k=(horizon+block-1)//block; totals=[]
    for _ in range(draws):
        starts=rng.integers(0,t-block+1,size=(k,1 if synchronous else n))
        idx=(starts[:,None,:]+np.arange(block)[None,:,None]).reshape(k*block,-1)[:horizon]
        totals.append(x[idx,np.arange(n)].sum())
    return np.asarray(totals)

"""Sparse solution of the row-normalized discrete objective in ipbse origin/master."""
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from qrm import extrapolate


@lru_cache(maxsize=4)
def stencil(m):
    # Master collocates on m endpoint-inclusive nodes but uses width/m in differences.
    identity = sparse.eye(m, format='csr')
    backward = identity - sparse.eye(m, k=-1, format='csr')
    second = sparse.diags([1., -2., 1.], [-1, 0, 1], shape=(m, m))
    free = np.arange(m*m).reshape(m, m)[1:, 1:-1].ravel()
    dt = sparse.kron(backward, identity, format='csr')[free] * (255*m/2)
    ds = sparse.kron(identity, second, format='csr')[free]
    return free, dt, ds


def master_forecast(history, stock_bid, stock_ask, betas, m):
    free, dt, ds = stencil(m)
    days = np.linspace(0, 2, m)
    x = np.linspace(0, 1, m)
    bid, ask, iv = [extrapolate(v, days) for v in history.T]
    width = stock_ask - stock_bid
    stock = stock_bid + x*width
    factor = 0.5*(iv[1:, None]*stock[None, 1:-1]*(m/width))**2
    op = dt + ds.multiply(factor.reshape(-1, 1))
    # Solve for a correction to F, zero on the lateral and initial boundaries.
    # F is linear in stock, so L(F) equals its time difference on each free node.
    lift = bid[:, None]*(1-x) + ask[:, None]*x
    residual = (-np.diff(lift[:, 1:-1], axis=0)*(255*m/2)).ravel()
    block = op.tocsr()[:, free]
    invnorm = 1/np.sqrt(np.asarray(block.power(2).sum(axis=1)).ravel())
    A = block.multiply(invnorm[:, None]).tocsr()
    normal = (A.T @ A).tocsc()
    rhs = A.T @ (residual*invnorm)
    identity = sparse.eye(len(free), format='csc')
    # Original predict_parallel.py indices in the array of unknowns.
    i = int(np.ceil(m/2-1))
    j = int(np.ceil((m-2)/2))
    predictions = []
    for beta in betas:
        correction = spsolve(normal + beta*identity, rhs).reshape(m-1, m-2)
        field = lift[1:, 1:-1] + correction
        predictions.append(field[[i, -1], j])
    return np.array(predictions), extrapolate(history[:,1], np.array([1,2]))

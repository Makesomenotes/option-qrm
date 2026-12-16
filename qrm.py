"""Finite differences for the 2015 preprint and the 2022 course paper."""
from functools import lru_cache

import numpy as np
from scipy.linalg import lstsq


def extrapolate(values, days):
    a, b, c = values
    return c + days * (c - b) + days * (days + 1) * (c - 2*b + a) / 2


@lru_cache(maxsize=4)
def operators(n):
    # Basis functions for the correction, zero on the initial and lateral edges.
    free = np.arange((n+1)**2).reshape(n+1, n+1)[1:, 1:-1].ravel()
    basis = np.eye((n+1)**2)[:, free].reshape(n+1, n+1, -1)
    return derivatives(basis)


def derivatives(field):
    dt = 2 / (255 * (field.shape[0]-1))
    dx = 1 / (field.shape[1]-1)
    time = np.diff(field, axis=0) / dt
    space = np.diff(field, axis=1) / dx
    return (field[1:, 1:-1], time[:, 1:-1], space[1:],
            np.diff(space, axis=1)[1:] / dx,
            np.diff(time, axis=0)[:, 1:-1] / dt, np.diff(time, axis=1) / dx)


def forecast(history, stock_bid, stock_ask, alphas, n, version):
    """history has three ascending rows of option bid, ask and annual IV."""
    days = np.linspace(0, 2, n+1)
    x = np.linspace(0, 1, n+1)
    bid, ask, iv = [extrapolate(series, days) for series in history.T]
    lift = bid[:, None]*(1-x) + ask[:, None]*x
    width = stock_ask-stock_bid
    s = stock_bid+x[1:-1]*width
    scaled = version == 'course2022'
    length = 1 if scaled else width
    coefficient = .5 * (iv[1:, None]*s / width)**2 * (255 if scaled else 1)
    basis = operators(n)
    pde = basis[1] + coefficient[:, :, None]*basis[3]
    # Lift is affine in x, so its spatial second derivative is exactly zero.
    dlift = derivatives(lift[:, :, None])
    rhs = -dlift[1].ravel()
    scales = [1, 1, 1/length, 1/length**2, 1, 1/length]
    cols = n*(n-1)
    reg = np.vstack([scale*op.reshape(-1, cols) for scale, op in zip(scales, basis)])
    target = (-np.concatenate([scale*op.ravel() for scale, op in zip(scales, dlift)])
              if scaled else np.zeros(len(reg)))
    result = []
    for alpha in alphas:
        A = np.vstack([pde.reshape(-1, cols), np.sqrt(alpha)*reg])
        b = np.r_[rhs, np.sqrt(alpha)*target]
        scale = np.linalg.norm(A, axis=0)
        sol, _, rank, _ = lstsq(A/scale, b, lapack_driver='gelsy')
        if rank < cols:
            raise ArithmeticError("Rank-deficient QRM solve")
        field = lift.copy()
        field[1:, 1:-1] += (sol/scale).reshape(n, n-1)
        result.append(field[[n//2, n], n//2])
    return np.array(result), ask[[n//2, n]]

"""Section 6 of the 2022 paper. Compute the three linear response functions once per IV."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.special import ndtr
from scipy.sparse.linalg import splu

from progress import Progress
from qrm import extrapolate


def weights(n, sigma_hat, alpha=.01):
    # Constant IV and relative spreads make the normalized PDE independent of stock level.
    I = sp.eye(n+1,format='csr')
    diff = I[1:]-I[:-1]
    d2 = diff[1:]-diff[:-1]
    dt = 2/(255*n)
    ops = [sp.kron(a,b,format='csr') for a,b in [
        (I[1:],I[1:-1]), (diff/dt,I[1:-1]), (I[1:],diff*n),
        (I[1:],d2*n**2), (d2/dt**2,I[1:-1]), (diff/dt,diff*n)]]
    x = np.linspace(0,1,n+1)
    coeff = 255/2*(sigma_hat*(.99+.02*x[1:-1])/.02)**2
    L = ops[1] + sp.diags(np.tile(coeff,n)) @ ops[3]
    A = sp.vstack([L,*[np.sqrt(alpha)*op for op in ops]],format='csr')
    free = np.arange((n+1)**2).reshape(n+1,n+1)[1:,1:-1].ravel()
    B = A[:,free]
    # Input columns are unit impulses at t=-2,-1,0 in the option mid.
    extrap = np.stack([extrapolate(h,np.linspace(0,2,n+1)) for h in np.eye(3)],axis=1)
    lift = (extrap[:,None,:]*(.99+.02*x[None,:,None])).reshape(-1,3)
    norm = np.sqrt(np.asarray(B.power(2).sum(axis=0)).ravel())
    C = B @ sp.diags(1/norm)
    rhs = -C.T @ (A @ lift)
    normal = (C.T @ C).tocsc()
    lu = splu(normal)
    z = lu.solve(rhs)
    # Iterative refinement against the rectangular least-squares residual.
    z += lu.solve(-C.T @ (C @ z + A @ lift))
    lift[free] += z/norm[:,None]
    return lift.reshape(n+1,n+1,3)[n//2,n//2]


def stock_paths(seed, count):
    rng = np.random.default_rng(seed)
    dt, sig = 1/255, .2
    # Consecutive 90-session lives. No window crosses the reissue date.
    lives = int(np.ceil(count/88))
    increments = rng.normal(-sig**2*dt/2,sig*np.sqrt(dt),(lives,90))
    stock = 100*np.exp(np.r_[0.,increments.ravel()].cumsum())
    starts = 90*np.arange(lives)[:,None]
    S = stock[starts+np.arange(91)]
    return S


def price_windows(S, iv, count):
    tau = np.arange(90,0,-1)/255
    v = np.empty_like(S)
    vol = iv*np.sqrt(tau)
    d1 = np.log(S[:,:-1]/100)/vol + .5*vol
    v[:,:-1] = np.maximum(0,S[:,:-1]*ndtr(d1)-100*ndtr(d1-vol))
    v[:,-1] = np.maximum(S[:,-1]-100,0)
    windows = np.lib.stride_tricks.sliding_window_view(v,4,axis=1).reshape(-1,4)[:count]
    return windows


def run(args):
    dt, sig = 1/255, .2
    S = stock_paths(args.seed, args.windows)
    rows = []
    progress = Progress(f'Симуляция seed={args.seed}, значения IV', 34)
    for iv in np.arange(5,39)/100:
        windows = price_windows(S, iv, args.windows)
        pred = windows[:,:3] @ weights(args.grid,iv)
        actual_up = windows[:,3]>=windows[:,2]
        pred_up = pred>=windows[:,2]
        p = ndtr((sig**2-iv**2)*np.sqrt(dt)/(2*np.sqrt(sig**2+iv**2)))
        sd = np.sqrt(p*(1-p)/len(windows))
        rows.append(dict(iv=iv,zeta=(pred_up & actual_up).mean(),p=p,lower=p-sd,upper=p+sd,
                         n=len(windows),actual_up=actual_up.mean(),pred_up=pred_up.mean()))
        progress.update(len(rows))
    with Path(args.output).open('x') as stream:
        pd.DataFrame(rows).to_csv(stream,index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--windows',default=2000,type=int)
    parser.add_argument('--seed',default=20,type=int)
    parser.add_argument('--grid',default=100,type=int)
    args = parser.parse_args()
    if args.grid<4 or args.grid%2 or args.windows<1:
        parser.error("Grid must be even and windows positive")
    if args.output is None:
        args.output = Path(f'output/seed_check/seed_{args.seed}.csv')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    run(args)

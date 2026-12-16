"""Select regularization on independent simulated stock trajectories."""
import json

import numpy as np
import pandas as pd
import torch

from progress import Progress
from experiment import ALPHAS, FEATURES, selector
from qrm import extrapolate
from simulation import price_windows, stock_paths, weights


def path_examples(seed, windows, coefficients):
    stock = stock_paths(seed, windows)
    parts = []
    for iv, matrix in coefficients.items():
        prices = price_windows(stock, iv, windows)
        mid = prices[:, :3]
        n = len(mid)
        features = np.column_stack([
            mid, np.diff(mid, axis=1), .02*mid, np.full(n, iv),
            np.zeros(n), np.full(n, .02/.99)])
        part = pd.DataFrame(features, columns=FEATURES)
        part['seed'] = seed
        part['window'] = np.arange(n)
        part['iv'] = iv
        part['mid1'] = prices[:, 3]
        for alpha, w in zip(ALPHAS, matrix):
            part[f'p1_{alpha:g}'] = mid @ w
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def synthetic(args):
    seeds = list(range(args.first_seed, args.first_seed + sum(args.paths)))
    a, b, _ = args.paths
    split = {'train': seeds[:a], 'validation': seeds[a:a+b], 'test': seeds[a+b:]}
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(seeds=split, grid_intervals=args.grid, windows_per_iv=args.windows,
                    alphas=ALPHAS.tolist(), training_seed=20)
    (out/'settings.json').write_text(json.dumps(settings, indent=2))
    coefficients = {}
    progress = Progress('Коэффициенты QRM, значения IV', 34)
    for iv in np.arange(5, 39)/100:
        coefficients[iv] = [weights(args.grid, iv, alpha) for alpha in ALPHAS]
        progress.update(len(coefficients))
    def examples(group):
        progress = Progress(f'Подготовка траекторий {group}', len(split[group]))
        frames = []
        for seed in split[group]:
            frames.append(path_examples(seed, args.windows, coefficients))
            progress.update(len(frames))
        return pd.concat(frames, ignore_index=True)
    train, val, test = (examples(name) for name in split)
    idx, global_idx, model = selector(train,val,test)
    torch.save(model,out/'selector.pt')
    predictions = test[[f'p1_{a:g}' for a in ALPHAS]].to_numpy()
    actual = test.mid1.to_numpy()
    today = test.x2.to_numpy()
    chosen = {
        'fixed_0.01': test['p1_0.01'].to_numpy(),
        'global_validation': predictions[:,global_idx],
        'neural': predictions[np.arange(len(test)),idx],
        'quadratic': extrapolate(test[FEATURES[:3]].to_numpy().T, 1),
    }
    detail = test[['seed','window','iv','x2','mid1']].rename(columns={'x2':'today'}).copy()
    detail['alpha_neural'] = ALPHAS[idx]
    detail['alpha_global_validation'] = ALPHAS[global_idx]
    metrics, curves = [], []
    for name, pred in chosen.items():
        detail[name] = pred
        err = pred-actual
        zeta = (pred>=today) & (actual>=today)
        metrics.append(dict(method=name,n=len(test),mae=np.abs(err).mean(),
                            rmse=np.sqrt(np.mean(err**2)),zeta=zeta.mean()))
        stats = pd.DataFrame(dict(seed=test.seed,iv=test.iv,zeta=zeta,ae=np.abs(err),
                                  actual_up=actual>=today,pred_up=pred>=today,
                                  zero_pair=(today==0)&(actual==0)))
        grouped = stats.groupby(['seed','iv'])
        curve = grouped.mean().rename(columns={'ae':'mae'})
        curve['n'] = grouped.size()
        curves.append(curve.assign(method=name).reset_index())
    detail.to_csv(out/'predictions.csv.gz',index=False)
    pd.concat(curves,ignore_index=True).to_csv(out/'curves.csv',index=False)
    table = pd.DataFrame(metrics)
    table.to_csv(out/'metrics.csv',index=False)
    maes = table.set_index('method').mae
    comparison = {f'neural_minus_{name}_mae':float(maes.neural-maes[name])
                  for name in chosen if name!='neural'}
    comparison['oracle_grid_mae_diagnostic_only'] = float(np.abs(predictions-actual[:,None]).min(axis=1).mean())
    (out/'comparison.json').write_text(json.dumps(comparison,indent=2))
    print(table.to_string(index=False))

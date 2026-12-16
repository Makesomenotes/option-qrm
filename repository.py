"""Checks and market experiment using the ipbse-master worktree."""
import argparse
import ast
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import exchange_calendars as xc
import numpy as np
import pandas as pd

from progress import Progress
from experiment import cache, report
from qrm import forecast
from master_qrm import master_forecast

FIELDS = {
    'OPTION_NAME': 'contract', 'DATE': 'date',
    'EOD_OPTION_PRICE_ASK': 'ask', 'EOD_OPTION_PRICE_BID': 'bid',
    'EOD_UNDERLYING_PRICE_ASK': 's_ask', 'EOD_UNDERLYING_PRICE_BID': 's_bid',
    'IVOL_LAST': 'iv', 'EOD_OPTION_PRICE_LAST': 'last',
}


def check_solvers(args):
    from simulation import weights
    rows = []
    progress = Progress('Сверка решателей, пары сетка/IV', 6)
    for n in (8, 16):
        for iv in (.05, .20, .38):
            direct = []
            for mid in np.eye(3):
                history = np.column_stack((.99*mid, 1.01*mid, np.full(3, iv)))
                pred, _ = forecast(history, 99., 101., [.01], n, 'course2022')
                direct.append(pred[0, 0])
            sparse_weights = weights(n, iv)
            rows.append(dict(grid=n, iv=iv, max_abs_diff=np.max(np.abs(sparse_weights-direct)),
                             w_old=sparse_weights[0], w_prev=sparse_weights[1], w_today=sparse_weights[2]))
            progress.update(len(rows))
    table = pd.DataFrame(rows)
    table.to_csv(args.output, mode='x', index=False)
    print(table.to_string(index=False))
    if not table.max_abs_diff.le(args.atol).all():
        raise SystemExit(f'Solver mismatch beyond {args.atol:g}')


def check_vici(args):
    source = args.repo / 'output/prediction/partitioned_0_prediction.csv'
    df = pd.read_csv(source)
    match = df[(df.option_name == 'VICI US 09/21/18 C17.5 Equity') &
               (pd.to_datetime(df.date, format='%m/%d/%Y') == '2018-06-19')]
    if len(match) != 1:
        raise ValueError(f'Expected one saved VICI window, found {len(match)}')
    row = match.iloc[0]
    data = ast.literal_eval(row.input)
    m, beta = int(row.grid_count), float(row.beta)
    expected = np.fromstring(row.estimates.strip('[]'), sep=' ')
    if expected.shape != (2,):
        raise ValueError(f'Invalid archived estimates: {row.estimates}')

    sys.path.insert(0, str(args.repo.resolve()))
    from model import num_solver
    if Path(num_solver.__file__).resolve() != (args.repo/'model/num_solver.py').resolve():
        raise RuntimeError('Imported solver is outside the specified master worktree')
    block = num_solver.DataBlock(**data)
    block.create_system(m, beta)
    print('VICI: расчёт исходного CG на двух горизонтах', flush=True)
    result = block.solve()
    print('VICI: исходный CG готов, сверяем разреженный решатель и варианты QRM', flush=True)
    field = result.x.reshape(m-1, m-2)
    reproduced = field[[math.ceil(m/2-1), m-2], math.ceil((m-2)/2)]
    history = np.column_stack([data['option_bid'], data['option_ask'], data['volatility']])
    output = pd.DataFrame({'horizon': [1, 2], 'archived': expected,
                           'master': reproduced, 'master_minus_archive': reproduced-expected,
                           'archive_real': ast.literal_eval(row.real)})
    fast, _ = master_forecast(history, data['stock_bid'], data['stock_ask'], [beta], m)
    output['master_sparse'] = fast[0]
    output['sparse_minus_master'] = fast[0]-reproduced
    for version in ['preprint', 'course2022']:
        pred, _ = forecast(history, data['stock_bid'], data['stock_ask'], [beta], args.grid, version)
        output[version] = pred[0]
    output['cg_success'] = bool(result.success)
    output['cg_message'] = str(result.message)
    output.to_csv(args.output, mode='x', index=False)
    print(output.to_string(index=False))
    print(f'master CG success={result.success}, message={result.message}; '
          f'master grid={m} nodes, project grid={args.grid} intervals; beta={beta}')
    if not np.isfinite(reproduced).all() or not np.allclose(reproduced, expected, atol=args.atol, rtol=0):
        raise SystemExit(f'Archive mismatch (absolute tolerance {args.atol:g} per horizon)')
    if not np.allclose(fast[0], reproduced, atol=args.atol, rtol=0):
        raise SystemExit('Sparse and original master predictions differ beyond tolerance')


def prepare(args):
    files = sorted((args.repo/'resources/partitioned').glob('partitioned_*.csv'))
    if not files:
        raise FileNotFoundError('Missing resources/partitioned in the specified worktree')
    data = pd.concat([pd.read_csv(f, usecols=list(FIELDS)) for f in files],
                     ignore_index=True).rename(columns=FIELDS)
    total = len(data)
    # Some Bloomberg partitions retain the original Excel serial day number.
    raw_dates = data.date.astype('string').str.strip()
    serial = raw_dates.str.fullmatch(r'[0-9]+(?:\.0+)?', na=False)
    dates = pd.to_datetime(raw_dates.mask(serial), format='%m/%d/%Y')
    if serial.any():
        days = pd.to_numeric(raw_dates.loc[serial]).astype('int64')
        dates.loc[serial] = pd.to_datetime(days, unit='D', origin='1899-12-30')
    data['date'] = dates
    print(f'Даты котировок: {total} строк, из них {serial.sum()} с датой Excel.', flush=True)
    # Standard Bloomberg equity call symbols in this collection.
    expiry = data.contract.str.extract(r' (\d{2}/\d{2}/\d{2}) C\d+(?:\.\d+)? Equity$')[0]
    expiry = pd.to_datetime(expiry, format='%m/%d/%y')
    data = data[data.date.le(expiry)].copy()
    if data.empty:
        raise ValueError('No dated equity calls found')
    sessions = xc.get_calendar('XNYS', start=data.date.min()-pd.Timedelta(days=10),
                               end=data.date.max()+pd.Timedelta(days=10)).sessions.tz_localize(None)
    data = data[data.date.isin(sessions)].copy()
    eligible = len(data)
    data = data.drop_duplicates()
    distinct = len(data)
    # Exclude the entire ambiguous contract/day. Never select a quote by its future result.
    conflict = data.duplicated(['contract','date'], keep=False)
    data = data[~conflict].sort_values(['contract','date'])
    print(f'{len(files)} files; {total} input rows; {total-eligible} outside eligible '
          f'contracts/sessions; {eligible-distinct} exact duplicates; '
          f'{conflict.sum()} conflicting rows excluded.')
    if data.empty:
        raise ValueError('No usable contract/date pairs')
    data.to_csv(args.output, mode='x', index=False, date_format='%Y-%m-%d')
    print(f'{len(data)} rows; {data.contract.nunique()} contracts; '
          f'{data.date.min().date()} to {data.date.max().date()}; IV as stored in partitioned CSVs.')


def market(args):
    # Splits use ordered forecast dates with a next-session target; no target values used.
    # Explicit stages can be re-used after interruption without trusting an unrelated cache.
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    quotes = out/'quotes.csv'
    candidates = out/'candidates.csv'
    prepare(SimpleNamespace(repo=args.repo, output=quotes))
    cache(SimpleNamespace(input=quotes, output=candidates, version=args.version,
                          fixed_only=False, grid=args.grid, limit=0))
    evaluate_market(candidates, out/'report')


def compare_market(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    quotes = out/'quotes.csv'
    prepare(SimpleNamespace(repo=args.repo, output=quotes))
    reports = []
    reference = None
    for solver, grid, predict in [('course2022',args.grid,None),
                                  ('master',args.master_nodes,master_forecast)]:
        print(f'Рыночный эксперимент: {solver}, решатель {len(reports)+1}/2',flush=True)
        folder = out/solver
        folder.mkdir()
        candidates = folder/'candidates.csv'
        cache(SimpleNamespace(input=quotes,output=candidates,version=solver,
                              fixed_only=False,grid=grid,limit=0), predict=predict)
        # Verify the entire labelled dataset before fitting the second selector.
        key_cols = ['contract','date','date1','mid','mid1','mid2']
        keys = pd.read_csv(candidates,usecols=key_cols)
        if reference is None:
            reference = keys
        elif not reference.equals(keys):
            raise ValueError('Candidate caches differ in keys, order or realized prices')
        evaluate_market(candidates,folder/'report')
        summary = pd.read_csv(folder/'report'/'metrics.csv')
        reports.append(summary.assign(solver=solver))
    all_metrics = pd.concat(reports,ignore_index=True)
    all_metrics.to_csv(out/'trading_metrics.csv',index=False)
    scores = all_metrics[['solver','method','n','mae','rmse','zeta']].drop_duplicates()
    scores.to_csv(out/'metrics.csv',index=False)
    wide = scores.pivot(index='solver',columns='method',values='mae')
    deltas = dict(neural_minus_fixed_by_solver=(wide.neural-wide['fixed_0.01']).to_dict(),
                  neural_minus_global_by_solver=(wide.neural-wide.global_validation).to_dict(),
                  master_minus_course_by_method=(wide.loc['master']-wide.loc['course2022']).to_dict(),
                  course_grid_intervals=args.grid, master_grid_nodes=args.master_nodes)
    (out/'comparison.json').write_text(json.dumps(deltas,indent=2))
    print(scores.to_string(index=False))


def evaluate_market(candidates, output):
    horizon = pd.read_csv(candidates, usecols=['date','date1','mid1']).dropna()
    dates = sorted(horizon.date.unique())
    if len(dates) < 10:
        raise ValueError('Need at least ten distinct usable decision dates')
    # Use actual series coverage rather than dates from the example in the README.
    opts = dict(input=str(candidates), output=str(output), fixed_only=False, eta=.03,
                val_start=dates[7*len(dates)//10], test_start=dates[85*len(dates)//100],
                test_end=horizon.date1.max())
    print(json.dumps(opts,indent=2),flush=True)
    report(SimpleNamespace(**opts))


def archive_windows(args, out):
    source = args.windows or args.repo/'output/prediction/syn_result1_prediction.csv'
    df = pd.read_csv(source)
    fields = [*(f'option_{side}{day}' for day in ('-2','-1','0') for side in ('bid','ask')),
              'stock_bid0','stock_ask0','ivol-2','ivol-1','ivol-0','est+1','real+1']
    numeric = df[fields].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError('Non-finite inputs or predictions in synthetic windows')
    records = []
    progress = Progress('Сверка архивных синтетических окон', len(numeric))
    for r in numeric.to_dict('records'):
        history = np.array([[r['option_bid'+day], r['option_ask'+day], r['ivol'+ivday]]
                            for day,ivday in [('-2','-2'),('-1','-1'),('0','-0')]])
        pred, _ = forecast(history,r['stock_bid0'],r['stock_ask0'],[.01],args.grid,'course2022')
        records.append((history[-1,2],history[-1,:2].mean(),r['real+1'],r['est+1'],pred[0,0]))
        progress.update(len(records))
    detail = pd.DataFrame(records,columns=['iv','today','actual','archived','course2022'])
    detail.to_csv(out/'windows.csv',index=False)
    actual_up = detail.actual >= detail.today
    summary = []
    for method in ['archived','course2022']:
        pred_up = detail[method] >= detail.today
        stats = pd.DataFrame({'iv': detail.iv.round(2), 'zeta': actual_up & pred_up,
                              'actual_up': actual_up, 'pred_up': pred_up,
                              'accuracy': actual_up == pred_up,
                              'mae': (detail[method]-detail.actual).abs()})
        means = stats.groupby('iv').mean()
        means['n'] = stats.groupby('iv').size()
        means['precision'] = means.zeta / means.pred_up.replace(0,np.nan)
        summary.append(means.assign(method=method).reset_index())
    metrics = pd.concat(summary,ignore_index=True)
    metrics.to_csv(out/'window_metrics.csv',index=False)
    print(metrics.to_string(index=False))


def figure(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files = args.simulations
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    archive_windows(args, out)
    if not files:
        return
    curves = []
    fig, axes = plt.subplots(1,3,figsize=(14,4),sharex=True,sharey=True)
    for path in files:
        d = pd.read_csv(path).sort_values('iv')
        d['precision'] = d.zeta / d.pred_up.replace(0,np.nan)
        d['accuracy'] = 1-d.pred_up-d.actual_up+2*d.zeta
        d['inside'] = d.zeta.between(d.lower,d.upper)
        for ax,metric in zip(axes,['zeta','precision','accuracy']):
            if not curves:
                ax.fill_between(d.iv,d.lower,d.upper,color='0.88')
                ax.plot(d.iv,d.p,color='black',ls='--',lw=1,label='p (formula 5.2)')
            ax.plot(d.iv,d[metric],label=path.stem)
            ax.set(xlabel='IV',title=metric)
        curves.append(d.assign(source=str(path)))
    axes[0].set_ylabel('Fraction of windows / conditional fraction')
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/'figure3.png',dpi=180)
    plt.close(fig)
    pd.concat(curves,ignore_index=True).to_csv(out/'curves.csv',index=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent/'author_reference',
                     help='Path to the author master worktree')
    subs = cli.add_subparsers(dest='command',required=True)
    solvers = subs.add_parser('check-solvers')
    solvers.add_argument('--atol', type=float, default=1e-9)
    solvers.add_argument('--output', type=Path, default=Path('output/solver_check.csv'))
    check = subs.add_parser('vici')
    check.add_argument('--output', type=Path, default=Path('output/vici.csv'))
    check.add_argument('--atol',type=float,default=1e-3)
    quotes = subs.add_parser('prepare')
    quotes.add_argument('--output',type=Path,default=Path('output/quotes.csv'))
    market_cmd = subs.add_parser('market')
    market_cmd.add_argument('--version',choices=['preprint','course2022'],default='course2022')
    fig_cmd = subs.add_parser('figure3')
    fig_cmd.add_argument('--simulations',nargs='+',type=Path,help='Existing simulation or seed CSVs')
    fig_cmd.add_argument('--windows',type=Path,help='Optional window CSV in the syn_result1 archive format')
    fig_cmd.add_argument('--output',type=Path,default=Path('output/fig3_check'))
    market_cmd.add_argument('--output',type=Path,default=Path('output/market_run'))
    for cmd in [check,fig_cmd,market_cmd]:
        cmd.add_argument('--grid',type=int,default=8)
    paired = subs.add_parser('compare-market')
    paired.add_argument('--grid',type=int,default=8,help='course2022 intervals')
    paired.add_argument('--master-nodes',type=int,default=20)
    paired.add_argument('--output',type=Path,default=Path('output/market_compare'))
    syn = subs.add_parser('synthetic-alpha')
    syn.add_argument('--grid',type=int,default=100)
    syn.add_argument('--first-seed',type=int,default=1000)
    syn.add_argument('--paths',type=int,nargs=3,default=[6,2,3],metavar=('TRAIN','VAL','TEST'))
    syn.add_argument('--windows',type=int,default=2000)
    syn.add_argument('--output',type=Path,default=Path('output/synthetic_compare'))
    evaluate = subs.add_parser('evaluate')
    evaluate.add_argument('--input',type=Path,required=True)
    evaluate.add_argument('--output',type=Path,default=Path('output/market_report'))
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command=='synthetic-alpha':
        if args.grid<4 or args.grid%2 or min(args.paths)<1 or args.windows<1 or args.first_seed<0:
            cli.error('Use a positive number of paths/windows, nonnegative seed and even grid >= 4')
        from synthetic_alpha import synthetic
        synthetic(args)
        sys.exit(0)
    if args.command=='compare-market' and args.master_nodes<4:
        cli.error('Master requires at least four nodes')
    if hasattr(args,'grid') and (args.grid<4 or args.grid>24 or args.grid%2):
        cli.error('Use an even project grid between 4 and 24 intervals')
    if args.command=='evaluate':
        evaluate_market(args.input,args.output)
    else:
        {'check-solvers':check_solvers,'vici':check_vici,'prepare':prepare,'market':market,'figure3':figure,'compare-market':compare_market}[args.command](args)

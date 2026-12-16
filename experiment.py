import argparse
import json
from pathlib import Path
from time import perf_counter

import exchange_calendars as xc
import numpy as np
import pandas as pd

from progress import Progress
from qrm import extrapolate, forecast

ALPHAS = np.array([.0001, .001, .01, .1, .5])
FEATURES = [f'x{i}' for i in range(11)]


def load_quotes(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    if 'quote_date' in df:
        df = df[df.option_type.str.upper().isin(['C', 'CALL'])].copy()
        keys = ['underlying_symbol', 'root', 'expiration', 'strike', 'option_type']
        if df[keys].isna().any().any():
            raise ValueError("Incomplete Cboe contract key")
        df['contract'] = df[keys].astype(str).agg('|'.join, axis=1)
        df = df.rename(columns={'quote_date':'date', 'bid_1545':'bid', 'ask_1545':'ask',
            'underlying_bid_1545':'s_bid', 'underlying_ask_1545':'s_ask',
            'implied_volatility_1545':'iv'})
        # A daily close would look ahead from 15:45.
        df['last'] = np.nan
    df['date'] = pd.to_datetime(df.date, errors='raise').dt.normalize()
    if df[['contract','date']].isna().any().any() or df.duplicated(['contract','date']).any():
        raise ValueError("Require one dated snapshot per contract and session")
    if 'last' not in df:
        df['last'] = np.nan
    cal = xc.get_calendar('XNYS', start=df.date.min()-pd.Timedelta(days=10),
                          end=df.date.max()+pd.Timedelta(days=10))
    sessions = cal.sessions.tz_localize(None)
    df['session'] = sessions.get_indexer(df.date)
    if (df.session < 0).any():
        raise ValueError("Non-session date")
    return df.sort_values(['contract','date'])


def cache(args, predict=None):
    df = load_quotes(args.input)
    out = Path(args.output)
    tmp = out.with_suffix(out.suffix+'.partial')
    if out.exists() or tmp.exists():
        raise FileExistsError("Choose a fresh output path")
    alphas = [.01] if args.fixed_only else ALPHAS
    start = perf_counter()
    count = 0
    pending = []
    total = int((df.groupby('contract').size()-2).clip(lower=0).sum())
    progress = Progress(f'{args.version}: просмотр окон котировок', total)
    scanned = 0
    for contract, group in df.groupby('contract', sort=False):
        quotes = group[['bid','ask','iv','s_bid','s_ask','last']].to_numpy(float)
        ids = group.session.to_numpy()
        dates = group.date.dt.strftime('%Y-%m-%d').to_numpy()
        for i in range(2, len(group)):
            scanned += 1
            progress.update(scanned-1)
            hist = quotes[i-2:i+1,:3]
            sb, sa = quotes[i,3:5]
            if (ids[i]-ids[i-2]!=2 or not np.isfinite(hist).all() or
                not np.isfinite([sb,sa]).all() or not 0 < sb < sa or
                (hist[:,0]<0).any() or (hist[:,1]<hist[:,0]).any() or (hist[:,2]<=0).any()):
                continue
            if predict is None:
                preds, asks = forecast(hist, sb, sa, alphas, args.grid, args.version)
            else:
                preds, asks = predict(hist, sb, sa, alphas, args.grid)
            if not np.isfinite(preds).all():
                raise ArithmeticError(f'Non-finite {args.version} prediction at {contract} {dates[i]}')
            mids = hist[:,:2].mean(axis=1)
            features = [*mids, *np.diff(mids), *(hist[:,1]-hist[:,0]), hist[-1,2],
                        hist[-1,2]-hist[-2,2], (sa-sb)/sb]
            row = dict(contract=contract, date=dates[i], session=ids[i], mid=mids[-1],
                       bid=hist[-1,0], ask=hist[-1,1], last=quotes[i,5],
                       ask1=asks[0], ask2=asks[1], version=args.version, grid=args.grid)
            row.update(zip(FEATURES, features))
            for h in (1,2):
                j = np.searchsorted(ids, ids[i]+h)
                ok = j<len(ids) and ids[j]==ids[i]+h
                b,a = quotes[j,:2] if ok else (np.nan,np.nan)
                valid = np.isfinite([b,a]).all() and 0<=b<=a
                row.update({f'date{h}': dates[j] if ok else None,
                            f'bid_f{h}':b if valid else np.nan, f'ask_f{h}':a if valid else np.nan,
                            f'mid{h}':(b+a)/2 if valid else np.nan,
                            f'last{h}':quotes[j,5] if ok else np.nan})
                for k,alpha in enumerate(alphas):
                    row[f'p{h}_{alpha:g}'] = preds[k,h-1]
            pending.append(row)
            count += 1
            if len(pending)==100 or (args.limit and count==args.limit):
                pd.DataFrame(pending).to_csv(tmp, mode='a', header=not tmp.exists(), index=False)
                pending.clear()
                if args.limit and count==args.limit:
                    print(f'{count} windows, {(perf_counter()-start)/count:.4f} s/window', flush=True)
            if args.limit and count==args.limit:
                break
        if args.limit and count==args.limit:
            break
    if not count:
        raise ValueError("No valid three-session windows")
    if pending:
        pd.DataFrame(pending).to_csv(tmp, mode='a', header=not tmp.exists(), index=False)
    tmp.rename(out)
    progress.update(scanned)
    print(f'Сохранено прогнозных окон: {count}; файл {out}',flush=True)


def selector(train, val, test):
    import torch
    from torch import nn
    torch.manual_seed(20)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mean, std = train[FEATURES].mean(), train[FEATURES].std(ddof=0).clip(lower=1e-8)
    def tensor(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    def inputs(frame):
        return tensor((frame[FEATURES]-mean)/std)
    def errors(frame):
        p = frame[[f'p1_{a:g}' for a in ALPHAS]].to_numpy()
        return np.abs(p-frame.mid1.to_numpy()[:,None])
    x, v = inputs(train), inputs(val)
    loss_table, valid_errors = errors(train), errors(val)
    # Subtract the common per-window loss to retain small alpha effects.
    regret = loss_table-loss_table.min(axis=1, keepdims=True)
    targets = tensor(regret/max(regret.mean(),1e-12))
    net = nn.Sequential(nn.Linear(len(FEATURES),32),nn.ReLU(),nn.Linear(32,len(ALPHAS))).to(device)
    opt = torch.optim.Adam(net.parameters(),lr=.001)
    best = np.inf
    progress = Progress(f'Обучение MLP ({device}), эпохи', 40)
    for epoch in range(40):
        for idx in torch.randperm(len(x),device=device).split(512):
            opt.zero_grad()
            nn.functional.mse_loss(net(x[idx]),targets[idx]).backward()
            opt.step()
        with torch.no_grad():
            choice = net(v).argmin(1).cpu().numpy()
        score = valid_errors[np.arange(len(val)),choice].mean()
        if score < best:
            best = score
            weights = {k:t.detach().clone() for k,t in net.state_dict().items()}
        progress.update(epoch+1)
    net.load_state_dict(weights)
    with torch.no_grad():
        idx = net(inputs(test)).argmin(1).cpu().numpy()
    checkpoint = dict(features=FEATURES, alphas=ALPHAS.tolist(),
                      mean=mean.tolist(), std=std.tolist(),
                      state_dict={k: v.cpu() for k,v in weights.items()})
    return idx, valid_errors.mean(axis=0).argmin(), checkpoint


def evaluate_trades(test, pred, rule, eta, until):
    trades = []
    for contract,g in test.assign(p1=pred[:,0],p2=pred[:,1]).groupby('contract'):
        resume = -1
        for r in g.itertuples():
            if r.session < resume:
                continue
            if rule=='preprint':
                legs = [(h,1) for h in (1,2) if getattr(r,f'p{h}')>=getattr(r,f'ask{h}')+.03]
            else:
                side = 1 if r.p1>=r.mid+eta else -1 if r.p1<r.mid-eta else 0
                legs = [(1,side)] if side else []
            for h,side in legs:
                resume = max(resume,r.session+h)
                end = getattr(r,f'date{h}')
                if pd.isna(end) or end>until:
                    trades.append((contract,r.date,h,side,np.nan,np.nan,np.nan))
                    continue
                entry = r.ask if side==1 else r.bid
                exit_quote = getattr(r,('bid_f' if side==1 else 'ask_f')+str(h))
                last = getattr(r,f'last{h}')
                last_pnl = side*(last-r.last) if r.last>0 and last>0 else np.nan
                err = abs(getattr(r,f'p{h}')-last)/last if last>0 else np.nan
                trades.append((contract,r.date,h,side,side*(exit_quote-entry),last_pnl,err))
    return pd.DataFrame(trades,columns=['contract','date','h','side','spread_pnl','last_pnl','last_rel_error'])


def report(args):
    d = pd.read_csv(args.input,dtype={'contract':str})
    train = d[(d.date<args.val_start) & (d.date1<args.val_start) & d.mid1.notna()]
    val = d[(d.date>=args.val_start) & (d.date<args.test_start) &
            (d.date1<args.test_start) & d.mid1.notna()]
    # All test decisions retained, even when the actual next quote is missing.
    test = d[(d.date>=args.test_start) & (d.date<args.test_end)].copy()
    scored = ((test.date1<=args.test_end) & test.mid1.notna()).to_numpy()
    if not scored.any():
        raise ValueError("No test outcomes within these dates")
    methods = {'fixed_0.01': np.full(len(test),.01)}
    if not args.fixed_only:
        if min(len(train),len(val))==0:
            raise ValueError("Empty training or validation split")
        idx, k, checkpoint = selector(train,val,test)
        methods.update(global_validation=np.full(len(test),ALPHAS[k]), neural=ALPHAS[idx])
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    if 'neural' in methods:
        import torch
        torch.save(checkpoint,out/'selector.pt')
    metrics = []
    methods['quadratic'] = None
    progress = Progress('Метрики и сделки, методы', len(methods))
    for step,(name,chosen) in enumerate(methods.items(),1):
        pred = np.empty((len(test),2))
        if chosen is None:
            mid_history = test[FEATURES[:3]].to_numpy().T
            pred = np.column_stack([extrapolate(mid_history, h) for h in (1, 2)])
        else:
            for a in np.unique(chosen):
                mask = chosen==a
                pred[mask] = test.loc[mask,[f'p1_{a:g}',f'p2_{a:g}']]
        e = pred[scored,0]-test.mid1.to_numpy()[scored]
        stats = dict(method=name,n=len(e),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),
                     zeta=np.mean((pred[scored,0]>=test.mid.to_numpy()[scored]) &
                                  (test.mid1.to_numpy()[scored]>=test.mid.to_numpy()[scored])))
        test[f'forecast_{name}'] = pred[:,0]
        if chosen is not None:
            test[f'alpha_{name}'] = chosen
        for rule in ['preprint','course2022']:
            tr = evaluate_trades(test,pred,rule,args.eta,args.test_end)
            tr.to_csv(out/f'{name}_{rule}_legs.csv',index=False)
            row = dict(stats,rule=rule,legs=len(tr),contracts=test.contract.nunique())
            for col in ['spread_pnl','last_pnl']:
                sums = tr.groupby('contract')[col].sum(min_count=1)
                missing = tr[col].isna().groupby(tr.contract).any()
                complete = sums[~missing].dropna()
                row[col+'_priced_legs'] = tr[col].count()
                row[col+'_sum_priced'] = tr[col].sum(min_count=1)
                row[col+'_unresolved_contracts'] = int(missing.sum())
                row[col+'_profitable_pct_all_resolved'] = (100*(complete>0).sum() /
                    max(1,test.contract.nunique()-missing.sum()))
            row['mean_contract_relative_last_error'] = tr.groupby('contract').last_rel_error.mean().mean()
            one_day = tr.loc[tr.h==1]
            row['one_day_macro_relative_last_error'] = one_day.groupby('contract').last_rel_error.mean().mean()
            metrics.append(row)
        progress.update(step)
    if 'neural' in methods:
        actual = test.loc[scored,'mid1'].to_numpy()
        errors = np.abs(test.loc[scored,[f'p1_{a:g}' for a in ALPHAS]].to_numpy()-actual[:,None])
        comparison = {'oracle_grid_mae_diagnostic_only':float(errors.min(axis=1).mean()),
                      'median_forecast_range_across_alphas':float(np.median(np.ptp(
                          test.loc[scored,[f'p1_{a:g}' for a in ALPHAS]].to_numpy(),axis=1)))}
        for name in ['fixed_0.01','global_validation','quadratic']:
            delta = (np.abs(test.loc[scored,'forecast_neural']-actual) -
                     np.abs(test.loc[scored,'forecast_'+name]-actual))
            groups = delta.groupby(test.loc[scored,'date']).agg(['sum','count']).to_numpy()
            nd = len(groups)
            rng = np.random.default_rng(20)
            block = min(5,nd)
            draws = []
            for _ in range(2000):
                starts = rng.integers(nd,size=int(np.ceil(nd/block)))
                ids = ((starts[:,None]+np.arange(block))%nd).ravel()[:nd]
                total, count = groups[ids].sum(axis=0)
                draws.append(total/count)
            comparison[name] = dict(delta_mae=float(delta.mean()),test_dates=nd,
                                    paired_block_ci95=np.quantile(draws,[.025,.975]).tolist())
        (out/'comparison.json').write_text(json.dumps(comparison,indent=2))
    test.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    print(pd.DataFrame(metrics).to_string(index=False))
    (out/'settings.json').write_text(json.dumps(vars(args),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('cache')
    prep.add_argument('--grid',type=int,default=8,help='even intervals per axis, dense QR')
    prep.add_argument('--version',choices=['preprint','course2022'],default='preprint')
    prep.add_argument('--limit',type=int,default=0)
    rep = sub.add_parser('report')
    for key in ['val-start','test-start','test-end']:
        rep.add_argument('--'+key,required=True)
    rep.add_argument('--eta',type=float,default=.03)
    for p in [prep,rep]:
        p.add_argument('--input',required=True)
        p.add_argument('--output',default='output/candidates.csv' if p is prep else 'output/comparison')
        p.add_argument('--fixed-only',action='store_true')
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.command=='cache':
        if args.grid<4 or args.grid%2 or args.grid>24 or args.limit<0:
            parser.error('Use an even grid from 4 to 24 and a nonnegative limit')
        cache(args)
    else:
        if not args.val_start<args.test_start<args.test_end or args.eta<=0:
            parser.error('Use ordered ISO dates and a positive eta')
        report(args)

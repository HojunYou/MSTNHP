"""2018 Pakistan evaluation. Original splits are separate, revised targets paired."""
import csv
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
RUNS = {
    'original': [('tnhp','226762_22766988396032_251218-161051',3430,85,6),
                 ('mstnhp','246830_22981040100352_250927-112407',4164,98,19)],
    'rev': [('tnhp','243500_22856777455424_261124-144403',1622,103,24),
            ('mstnhp','12534_23052896257856_261124-144405',4951,103,24)]}
NS = 40


def write(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with path.open('rb') as f:
        return pickle.load(f)


def arrays(seq):
    t = np.array([e['time_since_start'] for e in seq],float)
    m = np.array([e['type_event'] for e in seq],int)
    if np.any(np.diff(t)<0) or np.any((m<0)|(m>3)) or not np.isfinite(t).all():
        raise ValueError('Invalid times or types')
    np.testing.assert_allclose(np.diff(t),[e['time_since_last_event'] for e in seq[1:]])
    return t,m


def forecast(rate, n=384):
    # Midpoint hazards, integrated exactly within each piecewise-constant bin.
    # No observed target, future location or gap enters this function.
    horizon = 64.
    for _ in range(12):
        edges = np.expm1(np.linspace(0,np.log1p(100*horizon),n+1))/100
        width = np.diff(edges)
        lam = rate(edges[:-1]+width/2)
        total = lam.sum(1)
        if np.any(lam<0) or not np.isfinite(lam).all() or np.any(total<=0):
            raise ValueError('Invalid intensity')
        h = total*width
        survival = np.exp(-np.r_[0.,np.cumsum(h)])
        if survival[-1] < 1e-10:
            mass = survival[:-1]*(-np.expm1(-h))
            mean = np.sum(mass/total)
            prob = (mass/total) @ lam
            np.testing.assert_allclose(prob.sum(),1,atol=1e-8)
            return mean,prob/prob.sum(),survival[-1]
        horizon *= 2
    raise ArithmeticError('Forecast tail unresolved')


def compensate(rate, gap):
    if gap == 0:
        return np.zeros(4)
    edges = np.expm1(np.linspace(0,np.log1p(100*gap),257))/100
    return np.diff(edges) @ rate((edges[1:]+edges[:-1])/2)


def model_rates(seq, run, spatial):
    import torch
    import yaml
    from easy_tpp.model.torch_model.torch_nhp import NHP
    from easy_tpp.model.torch_model.torch_stnhp import STNHP
    path = run/'models/saved_model'
    cfg, = run.glob('*output.yaml')
    opts = yaml.safe_load(cfg.read_text())['model_config']
    weights = torch.load(path,map_location='cpu',weights_only=True)
    hidden = weights['layer_type_emb.weight'].shape[1]
    assert hidden == opts['hidden_size']
    comps = weights['rnn_cell.layer_decay.0.weight'].shape[0]//hidden-1 if spatial else 0
    if spatial and comps!=3:
        raise ValueError(f'Expected 3 spatial inputs, found {comps}')
    specs = dict(opts.get('model_specs') or {})
    specs['bias'] = 'layer_intensity.0.bias' in weights
    poly = ROOT/'data/gtd_pakistan/pakistan_polygon_norm.pkl'
    config = SimpleNamespace(hidden_size=hidden, num_event_types=4, num_event_types_pad=5,
        pad_token_id=4, model_specs=specs, gpu=-1, thinning=None, n_comps=comps,
        polygon_path=str(poly) if spatial else None, spatial_npoints=NS,
        loss_integral_num_sample_per_step=opts['loss_integral_num_sample_per_step'])
    model = (STNHP if spatial else NHP)(config)
    model.load_state_dict(weights,strict=True)
    model.eval()
    t,m = arrays(seq)
    time = torch.tensor(t[None],dtype=torch.float32)
    gaps = torch.tensor(np.diff(t,prepend=t[0])[None],dtype=torch.float32)
    marks = torch.tensor(m[None],dtype=torch.long)
    print(path, 'hidden',hidden,'components',comps,'SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
    if spatial:
        xy = torch.tensor([[e['location_from_origin'] for e in seq]],dtype=torch.float32)
        batch = time,gaps,xy,torch.zeros_like(xy),marks,None,None,None
        _,decays,states = model.forward(batch)
        ds = model.make_multiple_dspace_loss_samples(xy)[0].norm(dim=-1)
        if ds.shape[1]==0:
            raise ValueError('Empty spatial grid')
        print('Polygon grid area', ds.shape[1]*model.unit_area,'polygon area',model.polygon.area)
    else:
        _,states = model.forward((time,gaps,marks,None,None,None))
    # Check that changing the first unseen event cannot alter the forecast state.
    j = len(t)//2
    altered = [x.clone() if x is not None else None for x in
               (batch if spatial else (time,gaps,marks,None,None,None))]
    altered[0][:,j+1:] += 1
    altered[1][:,j+1] += 1
    altered[4 if spatial else 2][:,j+1] = (marks[:,j+1]+1)%4
    if spatial:
        altered[2][:,j+1] *= -1
    check = model.forward(tuple(altered))
    torch.testing.assert_close(check[-1][:,:j+1],states[:,:j+1])
    if spatial:
        torch.testing.assert_close(check[1][:,:j+1],decays[:,:j+1])
    print('PASS: prefix states unchanged under future event perturbation')
    # Both forward passes cache causal states immediately after event i.
    for i in range(len(t)-1):
        if spatial:
            cell,bar,output = states[0,i].unbind(0)
            decay = decays[0,i]
        else:
            cell,bar,decay,output = states[0,i].unbind(0)

        def rate(u,cell=cell,bar=bar,decay=decay,output=output,i=i):
            dt = torch.as_tensor(u,dtype=cell.dtype)
            if spatial:
                blocks = []
                for v in dt.split(32):
                    grid = ds[i]
                    lag = v[:,None,None].expand(-1,len(grid),1)
                    dist = grid[None].expand(len(v),-1,-1)
                    _,h = model.rnn_cell.decay(cell,bar,decay,output,lag,dist)
                    blocks.append(model.layer_intensity(h).double().sum(1)*model.unit_area)
                return torch.cat(blocks).cpu().numpy()
            _,h = model.rnn_cell.decay(cell,bar,decay,output,dt[:,None])
            return model.layer_intensity(h).double().cpu().numpy()
        yield rate


def metrics(label, actual, target, predicted, guessed):
    error = predicted-actual
    return dict(method=label,targets=len(target),time_rmse_days=np.sqrt(np.mean(error**2)),
                time_mae_days=np.mean(abs(error)),accuracy=np.mean(guessed==target),
                type_error=np.mean(guessed!=target))


def diagnostics(folder,t,m,inc):
    # Condition on event 0. Aggregate observed jumps at equal recorded dates.
    obs = np.eye(4)[m[1:]]
    obs = np.column_stack([obs,np.ones(len(obs))])
    fit = np.column_stack([inc,inc.sum(1)])
    for k in range(5):
        fig,ax = plt.subplots(figsize=(6,2.7),layout='constrained')
        ax.step(t,np.r_[0,obs[:,k].cumsum()],where='post',color='black',label='Observed')
        ax.plot(t,np.r_[0,fit[:,k].cumsum()],color='#1265ad',label='Integrated intensity')
        ax.set(xlabel='Days since first event',ylabel='Cumulative count')
        ax.legend(frameon=False)
        fig.savefig(folder/('counts_all.pdf' if k==4 else f'counts_type{k}.pdf'))
        plt.close(fig)
    z = fit[:,-1]
    p = (np.arange(len(z))+.5)/len(z)
    fig,axes = plt.subplots(1,3,figsize=(10,3),layout='constrained')
    a,b,c = axes
    a.scatter(-np.log1p(-p),np.sort(z),s=10)
    lim = max(z.max(),-np.log1p(-p[-1]))
    a.plot([0,lim],[0,lim],'k--')
    a.set(xlabel='Exponential quantile',ylabel='Rescaled gap')
    b.step(np.r_[0,np.sort(-np.expm1(-z)),1],np.r_[0,(np.arange(len(z))+1)/len(z),1],where='post')
    b.plot([0,1],[0,1],'k--')
    b.set(xlabel='Transformed gap',ylabel='Empirical CDF')
    lags = np.arange(1,11)
    c.bar(lags,[np.corrcoef(z[:-j],z[j:])[0,1] if min(np.ptp(z[:-j]),np.ptp(z[j:]))>0 else np.nan for j in lags])
    c.set(xlabel='Lag',ylabel='Residual correlation')
    fig.savefig(folder/'residuals.pdf')
    plt.close(fig)


def evaluate(out,group,setting):
    name,run_id,epoch,n,ties = setting
    dataset = 'pakistan_'+group
    data = ROOT/'data'/dataset/name
    run = (data if group=='original' else ROOT/'checkpoints'/dataset/name)/run_id
    folder = out/group/name
    folder.mkdir(parents=True)
    seq, = load(data/'test.pkl')['test']
    t,m = arrays(seq)
    gaps = np.diff(t)
    if (len(t),sum(gaps==0),len(np.unique(t)))!=(n,ties,79):
        raise ValueError(f'Unexpected split {data}')
    train = [arrays(s) for s in load(data/'train.pkl')['train']]
    mean_gap = np.concatenate([np.diff(tt) for tt,_ in train]).mean()
    mode = np.bincount(np.concatenate([mm[1:] for _,mm in train]),minlength=4).argmax()
    rows,inc = [],[]
    for i,rate in enumerate(model_rates(seq,run,name=='mstnhp')):
        pred,prob,tail = forecast(rate)
        if i in (0, len(gaps)//2, len(gaps)-1):
            fine, p_fine, _ = forecast(rate,768)
            print('Time grid check',i,'gap difference',abs(fine-pred),
                  'max probability difference',np.max(abs(p_fine-prob)))
        increment = compensate(rate,gaps[i])
        inc.append(increment)
        row = dict(target_index=i+1,history_day=t[i],target_day=t[i+1],gap=gaps[i],
                   forecast_gap=pred,actual_type=m[i+1],forecast_type=prob.argmax(),
                   residual=increment.sum(),tail=tail)
        row.update({f'p{k}':prob[k] for k in range(4)})
        row.update({f'integral{k}':increment[k] for k in range(4)})
        rows.append(row)
    write(folder/'predictions.csv',rows)
    pred = np.array([r['forecast_gap'] for r in rows])
    guessed = np.array([r['forecast_type'] for r in rows])
    scores = [metrics(name,gaps,m[1:],pred,guessed),
              metrics('training_mean_and_mode',gaps,m[1:],np.full_like(gaps,mean_gap),np.full_like(guessed,mode))]
    write(folder/'scores.csv',scores)
    print(group,scores)
    confusion = np.zeros((4,4),int)
    np.add.at(confusion,(m[1:],guessed),1)
    np.savetxt(folder/'confusion_actual_rows.csv',confusion,delimiter=',',fmt='%d')
    diagnostics(folder,t,m,np.stack(inc))
    info = dict(run=run_id,epoch=epoch,train_mean_days=float(mean_gap),train_mode=int(mode),
                zero_gaps=ties,observed_after_first=n-1,integrated_count=float(np.sum(inc)))
    if group=='original':
        log = (run/'log').read_text(errors='replace')
        match = re.search(rf'Epoch\s+{epoch}\s+\(test\).*?test loglike is ([\d.eE+-]+), num_events is (\d+)',log)
        if not match or int(match[2])!=n-1:
            raise ValueError(f'Check original test log at epoch {epoch}')
        info['logged_test_loglike_per_event'] = float(match[1])
    (folder/'fit.json').write_text(json.dumps(info,indent=2))
    return np.column_stack((t,m)),scores[0],rows


def main():
    import torch
    torch.set_num_threads(1)
    out = ROOT/'evaluation_results/pakistan_point5'/('run_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(parents=True,exist_ok=False)
    with torch.no_grad():
        for group,settings in RUNS.items():
            results = [evaluate(out,group,s) for s in settings]
            if group=='rev':
                a,b = results
                np.testing.assert_array_equal(a[0],b[0])
                write(out/'rev/comparison.csv',[a[1],b[1]])
                write(out/'rev/paired.csv',[dict(target_index=x['target_index'],gap=x['gap'],
                    actual_type=x['actual_type'],tnhp_gap=x['forecast_gap'],mstnhp_gap=y['forecast_gap'],
                    tnhp_type=x['forecast_type'],mstnhp_type=y['forecast_type']) for x,y in zip(a[2],b[2])])
    print('Results',shutil.make_archive(str(out),'zip',out))


if __name__=='__main__':
    main()

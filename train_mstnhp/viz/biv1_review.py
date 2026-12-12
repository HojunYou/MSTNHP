"""Review 2 and 3. Keep common-history bands separate from manuscript training maps."""
import sys
import csv
import pickle
from pathlib import Path
from itertools import permutations
import numpy as np
from scipy.ndimage import maximum_filter
import biv1_windows as w
from biv1_windows import ROOT, GRID, plt

sys.path.insert(0, str(ROOT/'replication'))
import centre_study as c


def uniform(t):
    import torch
    # Same linspace and first-to-last event support as manuscript fitted curves.
    q = torch.linspace(0, 100, 1000, dtype=torch.float32).numpy().astype(float)
    return q[(q > t[0]) & (q < t[-1])]


def maxima(m):
    # Strict local maxima relative to available neighbours, including edge cells.
    ring = np.ones((3,3), bool)
    ring[1,1] = False
    ids = np.flatnonzero(m > maximum_filter(m, footprint=ring, mode='constant', cval=-np.inf))
    return ids[np.argsort(-m.ravel()[ids])]


def analyse(out, q, fields, t, xy, marks):
    np.savez_compressed(out/'scan.npz', times=q, grid=GRID, true=fields[:,0],
                        fitted=fields[:,1], event_times=t, xy=xy, marks=marks)
    with (out/'scan.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['type','time','true_count','fit_count','true_pair_distance',
                         'best_max_matching_error','both_within_0.2','rel_l2',
                         'true_peaks_xy','fit_peaks_xy'])
        for k in range(2):
            candidates = []
            for j,u in enumerate(q):
                a,b = fields[j,:,:,:,k]
                x,y = [GRID[maxima(m)] for m in (a,b)]
                sep = np.linalg.norm(x[0]-x[1]) if len(x)>=2 else 0.
                error = np.inf
                if len(x)>=2 and len(y)>=2:
                    error = min(max(np.linalg.norm(x[0]-p), np.linalg.norm(x[1]-r))
                                for p,r in permutations(y,2))
                rel = np.linalg.norm(b-a)/np.linalg.norm(a)
                writer.writerow([k,u,len(x),len(y),sep,error if np.isfinite(error) else '',
                                 int(error<=.2) if len(x)>=2 else '',rel,
                                 x.round(4).tolist(),y.round(4).tolist()])
                if sep >= .5:
                    candidates.append((error,j))
            n = len(candidates)
            print('Type',k,'separated true pair frames',n,'of',len(q),
                  'both within 0.2',sum(e<=.2 for e,j in candidates))
            if not n:
                continue
            # Illustrations only. Report the full scan including all misses.
            valid = [(e,j) for e,j in candidates if 0<j<len(q)-1]
            if not valid:
                continue
            for tag,(e,j) in [('widest_truth',max(valid,key=lambda a: np.linalg.norm(
                    np.diff(GRID[maxima(fields[a[1],0,:,:,k])[:2]],axis=0)))),
                              ('closest_fit',min(valid))]:
                if tag=='closest_fit' and not np.isfinite(e):
                    continue
                ix = [max(0,j-4),j,min(len(q)-1,j+4)]
                print(tag,'type',k,'times',q[ix],'max match distance',e)
                w.render(out/f'{tag}_type{k}',fields[ix][None],t,xy,marks,q[ix][None])


def scan(out):
    with (ROOT/'data/bistpp_bivariate_1/train.pkl').open('rb') as f:
        seq = pickle.load(f)['train'][0]
    t,xy,marks = c.arrays(seq)
    q = uniform(t)
    ckpt = ROOT/'data'/w.RUN/'models/saved_model'
    fields = w.calculate(seq,ckpt,queries=np.r_[q,w.WINDOWS.ravel()])
    old = fields[len(q):].reshape(4,3,2,40,40,2)
    prev = ROOT/'evaluation_results/biv1_manuscript/train_000/maps.npz'
    if prev.exists():
        with np.load(prev) as saved:
            for i,key in enumerate(['true','fitted']):
                np.testing.assert_allclose(old[:,:,i],saved[key],atol=1e-6,rtol=1e-5)
        print('Original 12 snapshots verified')
    w.render(out/'original',old,t,xy,marks)
    analyse(out,q,fields[:len(q)],t,xy,marks)


def fit(out, rep):
    seq = c.test_data(1)[34]
    t,xy,marks = c.arrays(seq)
    q = uniform(t)
    snaps = np.array([c.after(t,i) for i in (50,51,52)])
    # Sample both limits at every interior event plus a small positive lag.
    events = t[1:-1]
    later = events + np.minimum(.01,np.diff(t[1:])/2)
    limits = np.stack([events,np.nextafter(events,np.inf),later],axis=1)
    model = c.load_fit(rep)
    fields = w.calculate(seq,queries=np.r_[q,snaps,limits.ravel()],model=model)
    curves = fields.mean(axis=(2,3))*4
    n = len(q)
    diagnostic = curves[n+3:,1].reshape(-1,3,2)
    # Compare against prior event-aligned output when available.
    prior = c.OUTPUT/'full50'/f'rep_{rep:03d}'/'fixed.npz'
    delta = np.nan
    if prior.exists():
        with np.load(prior) as old:
            jumps = np.flatnonzero(np.diff(old['ts'])==0)
            # Prior evaluation includes the final event.
            np.testing.assert_allclose(old['ts'][jumps], t[1:])
            jumps = jumps[:-1]
            np.testing.assert_allclose(old['ts'][jumps], events)
            delta = np.max(abs(old['curve'][jumps+1]-diagnostic[:,1]))
            print('Max absolute post-event difference from old evaluation',delta)
    np.savez_compressed(out/f'fit_{rep:03d}.npz',times=q,truth=curves[:n,0],curve=curves[:n,1],
                        snaps=snaps,reference=fields[n:n+3,0],maps=fields[n:n+3,1],
                        diagnostic=diagnostic,limits=limits,delta=delta)


def summary(out):
    curves, maps, dips = [],[],[]
    with (out/'diagnostics.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['rep','type','uniform_min','pre_min','post_min','short_lag_min',
                         'max_abs_post_diff_vs_previous_both_types'])
        for r in range(1,51):
            with np.load(out/f'fit_{r:03d}.npz') as a:
                if r==1:
                    data = {k:a[k] for k in ('times','truth','snaps','reference','limits')}
                for key,v in data.items():
                    np.testing.assert_allclose(a[key],v)
                curves.append(a['curve'])
                maps.append(a['maps'])
                dips.append(a['diagnostic'])
                for k in range(2):
                    writer.writerow([r,k,curves[-1][:,k].min(),*dips[-1][:,:,k].min(0),a['delta']])
    with (out/'event_limits.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['rep','type','event_time','before','after','later_time','later_value'])
        for r,values in enumerate(dips,1):
            for times,levels in zip(data['limits'],values):
                for k in range(2):
                    writer.writerow([r,k,times[0],levels[0,k],levels[1,k],times[2],levels[2,k]])
    curves = np.stack(curves)
    mean = curves.mean(0)
    low,high = np.quantile(curves,[.025,.975],axis=0)
    avg,sd = np.mean(maps,0),np.std(maps,0,ddof=1)
    np.savez_compressed(out/'bands.npz',**data,curves=curves,low=low,high=high,mean=mean,
                        spatial_mean=avg,spatial_sd=sd,event_limits=dips,grid=GRID)
    for k in range(2):
        fig,ax = plt.subplots(figsize=(10,2.7),layout='constrained')
        q = data['times']
        ax.fill_between(q,low[:,k],high[:,k],color='#b9dcf6',label='Pointwise 2.5–97.5 percentiles')
        ax.plot(q,mean[:,k],color='#1562a9',lw=1,label='Mean fit')
        ax.plot(q,data['truth'][:,k],color='black',lw=.85,label='True')
        ax.margins(x=0)
        ax.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(0,1))
        fig.savefig(out/f'temporal_type{k}.pdf')
        plt.close(fig)
        fig,axes = plt.subplots(3,3,figsize=(9,8),layout='constrained')
        vals = np.stack([data['reference'][...,k],avg[...,k],sd[...,k]])
        for row,name in enumerate(['True','Mean fit','Fit SD']):
            for col,u in enumerate(data['snaps']):
                im = axes[row,col].imshow(vals[row,col],origin='lower',extent=(-1,1,-1,1),
                     interpolation='nearest',cmap='magma' if row==2 else 'viridis',
                     vmin=0 if row==2 else vals[:2].min(),
                     vmax=vals[2].max() if row==2 else vals[:2].max())
                if row==0:
                    axes[row,col].set_title(f't = {u:.4f}')
                if col==0:
                    axes[row,col].set_ylabel(name)
            if row:
                fig.colorbar(im,ax=axes[:2].ravel().tolist() if row==1 else axes[2].tolist(),shrink=.85)
        fig.savefig(out/f'spatial_type{k}.pdf')
        plt.close(fig)


if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    stage,folder = sys.argv[1:3]
    out = Path(folder)
    if stage=='fit':
        fit(out,int(sys.argv[3]))
    elif stage=='scan':
        scan(out)
    elif stage=='summary':
        summary(out)
    else:
        raise ValueError(stage)

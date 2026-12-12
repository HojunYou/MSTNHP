"""Manuscript Biv1 snapshots on the original 40 by 40 midpoint grid."""
from pathlib import Path
import argparse
import csv
import hashlib
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
from evaluation.intensity_metrics import biv1_reference, spatial_grid

RUN = "10388_22960129303552_250902-124406"
WINDOWS = np.array([[7.3,7.7,8.1], [21.7,22.1,22.5],
                    [84.9,85.3,85.7], [96.1,96.5,96.9]])
GRID = spatial_grid(40)[0]


def calculate(seq, checkpoint=None, *, queries=None, model=None):
    import torch
    from evaluation.model_intensity import load_model, sequence_arrays
    t, xy, marks = sequence_arrays(seq, 2, 100.)
    if model is None:
        model, dims = load_model(checkpoint, dict(hidden_size=32, n_comps=3, spatial_npoints=40),
                                 dict(num_event_types=2, pad_token_id=2))
        print(checkpoint, dims)
    model = model.float().eval()
    model.spatial_npoints = 40
    times = torch.tensor(t[None], dtype=torch.float32)
    places = torch.tensor(xy[None], dtype=torch.float32)
    gaps = torch.tensor([[e['time_since_last_event'] for e in seq]], dtype=torch.float32)
    types = torch.tensor(marks[None], dtype=torch.long)
    batch = (times, gaps, places, torch.zeros_like(places), types, None, None, None)
    fields = []
    with torch.no_grad():
        _, decays, states = model.forward(batch)
        # Same spatial sampler as make_multiple_equal_dtimespace_samples.
        offsets = model.make_multiple_dspace_loss_samples(places)[0]
        for u in (WINDOWS.flat if queries is None else queries):
            i = int(np.searchsorted(t, u, side="left"))-1
            if not 0 <= i < len(t)-1:
                raise ValueError(f"Time {u} outside first-to-last event range. Check sequence.")
            # torch.cartesian_prod orders y fastest. Align with the truth by coordinates.
            coords = (offsets[i,:,-1] + places[0,i]).numpy()
            ix, iy = np.rint((coords+1)*20-.5).astype(int).T
            order = np.argsort(40*iy+ix)
            np.testing.assert_allclose(coords[order], GRID, atol=1e-6)
            ds = torch.linalg.vector_norm(offsets[i], dim=-1)
            for j in range(min(3,i+1)):
                np.testing.assert_allclose(ds[order,-1-j].numpy(),
                    np.linalg.norm(GRID-xy[i-j],axis=1), atol=1e-6)
            dt = torch.full((len(GRID),), float(u-t[i]), dtype=ds.dtype)
            hidden = model.compute_states_at_sample_points(
                decays[:,i:i+1], states[:,i:i+1], dt, ds)
            fitted = model.layer_intensity(hidden)[0,0].numpy()[order]
            true = biv1_reference(u, GRID, t, xy, marks)
            if not np.isfinite(fitted).all():
                raise ValueError("Nonfinite model output")
            fields.append(np.stack([true, fitted]))
            if queries is not None:
                continue
            print(f"t={u:.1f}  previous event={i} at {t[i]:.6f}  next={t[i+1]:.6f}")
    if queries is not None:
        return np.stack(fields).reshape(-1, 2, 40, 40, 2)
    return np.stack(fields).reshape(4,3,2,40,40,2), t, xy, marks


def render(out, fields, t, xy, marks, windows=WINDOWS):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'maps.npz', times=windows, true=fields[:,:,0],
                        fitted=fields[:,:,1], grid=GRID, event_times=t, xy=xy, marks=marks)
    with (out/'snapshots.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['type','time','source','min','max','peak_x','peak_y',
                         'last_event_index','last_event_time','last_event_type','last_x','last_y'])
        for w, times in enumerate(windows):
            for k in range(2):
                maps = fields[w,:,:,:,:,k]
                name = f'window_{times[0]:04.1f}_type{k}'
                def draw(ax, m, u, limits):
                    im = ax.imshow(m, extent=(-1,1,-1,1), origin='lower',
                                   interpolation='nearest', cmap='viridis',
                                   vmin=limits[0], vmax=limits[1])
                    i = np.searchsorted(t,u)-1
                    for j in range(max(0,i-2),i+1):
                        ax.plot(*xy[j],marker='+' if j==i else 'o',ms=9 if j==i else 5,
                                color='white',mew=1.5,fillstyle='none',clip_on=False)
                    ax.set_xticks([-1,0,1])
                    ax.set_yticks([-1,0,1])
                    return im
                fig, axes = plt.subplots(2,3,figsize=(9,5.7),layout='constrained')
                for col,u in enumerate(times):
                    i = np.searchsorted(t,u)-1
                    for row,src in enumerate(['True','Fitted']):
                        m = maps[col,row]
                        im = draw(axes[row,col],m,u,(maps.min(), maps.max()))
                        writer.writerow([k,u,src,m.min(),m.max(),*GRID[m.argmax()],i,t[i],marks[i],*xy[i]])
                        if col == 0:
                            axes[row,col].set_ylabel(src)
                    axes[0,col].set_title(f't = {u:.1f}')
                fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.84)
                fig.savefig(out/(name+'_shared.pdf'))
                plt.close(fig)
                for col,u in enumerate(times):
                    fig, ax = plt.subplots(figsize=(3.55,3),layout='constrained')
                    m = maps[col,1]
                    im = draw(ax,m,u,(m.min(),m.max()))
                    fig.colorbar(im,ax=ax,shrink=.86)
                    fig.savefig(out/f'fitted_type{k}_t{u:04.1f}.pdf')
                    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence',type=int,default=0)
    args = parser.parse_args()
    data = ROOT/'data/bistpp_bivariate_1/train.pkl'
    ckpt = ROOT/'data'/RUN/'models/saved_model'
    print('Checkpoint SHA256',hashlib.sha256(ckpt.read_bytes()).hexdigest())
    with data.open('rb') as f:
        seq = pickle.load(f)['train'][args.sequence]
    print(data,'sequence',args.sequence,'events',len(seq),'first',seq[0])
    out = ROOT/'evaluation_results/biv1_manuscript'/f'train_{args.sequence:03d}'
    render(out,*calculate(seq,ckpt))
    print('Saved 8 shared comparisons and 24 adaptive fitted maps to',out)


if __name__ == '__main__':
    main()

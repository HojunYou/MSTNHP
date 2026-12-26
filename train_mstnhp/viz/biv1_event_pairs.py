"""Post-event Biv 1 maps for the original training sequence."""
import os
import pickle
import tempfile
import zipfile
from pathlib import Path
import biv1_windows as w
from evaluation.model_intensity import sequence_arrays
import numpy as np
import csv
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize

seqfile = w.ROOT / 'data/bistpp_bivariate_1/train.pkl'
checkpoint = w.ROOT / 'data' / w.RUN / 'models/saved_model'
with seqfile.open('rb') as stream:
    seq = pickle.load(stream)['train'][0]
t, xy, marks = sequence_arrays(seq, 2, 100.)
idx = np.array([4, 19, 78, 84])[:,None] + np.arange(3)
events = t[idx]
np.testing.assert_allclose(events, [[6.708264,7.367780,8.497884],
    [22.070826,22.329118,22.838062],[79.989699,85.225468,89.580823],
    [96.133054,96.242694,96.642125]], rtol=0, atol=5e-6)
queries = events.astype(float) + 1e-5
np.testing.assert_array_equal(np.searchsorted(t,queries,side='left')-1,idx)
if not np.all((events < queries) & (queries < t[idx+1])):
    raise ValueError("Post-event times must be strictly between successive events.")
print("Event times", events, "checkpoint", checkpoint)
fields = w.calculate(seq,checkpoint,queries=queries.ravel()).reshape(4,3,2,40,40,2)
if not np.isfinite(fields).all():
    raise ValueError("Nonfinite intensities")
root = w.ROOT/'evaluation_results/biv1_event_pairs'
root.mkdir(parents=True,exist_ok=True)
run = Path(tempfile.mkdtemp(prefix=os.getenv('SLURM_JOB_ID','local')+'_',dir=root))
out = run/'figures/biv1_event_pairs'
out.mkdir(parents=True)
np.savez_compressed(run/'maps.npz',times=queries,event_labels=events,event_indices=idx,
                    true=fields[:,:,0],fitted=fields[:,:,1],grid=w.GRID,event_times=t,xy=xy,marks=marks)
assert np.all(np.diff(t)>0) and set(marks)=={0,1}
with open(run/'markers.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['snapshot','event_index','time','type','x','y','latest'])
    for u in queries.flat:
        n=t.searchsorted(u,side='left')
        for j in range(max(0,n-3),n):
            writer.writerow([u,j,t[j],marks[j],*xy[j],int(j==n-1)])

for wi,times in enumerate(queries):
    for k in (0,1):
        fig,axes=plt.subplots(2,3,figsize=(10.7,5.55),layout='constrained')
        for c,u in enumerate(times):
            pair=fields[wi,c,:,:,:,k]
            assert np.isfinite(pair).all()
            norm=Normalize(pair.min(),pair.max())
            n=t.searchsorted(u,side='left')
            for r,field in enumerate(pair):
                ax=axes[r,c]
                im=ax.imshow(field,extent=(-1,1,-1,1),origin='lower',
                             interpolation='nearest',cmap='viridis',norm=norm)
                for j in range(max(0,n-3),n):
                    def symbol(shape,size):
                        ax.plot(*xy[j],marker=shape,ms=size,markerfacecolor='none',
                                color='white',mew=1.0,clip_on=False,zorder=5,
                                path_effects=[pe.withStroke(linewidth=1.65,foreground='#202431'),pe.Normal()])
                    symbol('o' if marks[j]==0 else '^', (7 if marks[j]==0 else 8) if j==n-1 else 5)
                    if j==n-1:
                        symbol('x',3.2)
                ax.set(xticks=[-1,0,1],yticks=[-1,0,1])
                if c==0: ax.set_ylabel(['True','Fitted'][r],fontsize=14)
            axes[0,c].set_title(f'$t={events[wi,c]:.1f}$',fontsize=14)
            bar=fig.colorbar(im,ax=axes[:,c].tolist(),shrink=.84,aspect=28,format='%.4f',
                             ticks=np.linspace(norm.vmin,norm.vmax,5))
            bar.ax.tick_params(labelsize=9)
        fig.savefig(out/f'window_{wi+1}_type{k}.pdf')
        plt.close(fig)

if len(list(out.glob('*.pdf')))!=8:
    raise RuntimeError('Missing output panels')
with zipfile.ZipFile(run.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
    for path in run.rglob('*'):
        if path.is_file():
            archive.write(path,path.relative_to(run))
    archive.write(Path(__file__).with_suffix('.tex'),'point3_figures.tex')
print('Saved',run.with_suffix('.zip'))

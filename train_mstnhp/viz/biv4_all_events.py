"""Post-event Biv 4 maps for the original training sequence."""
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

import hashlib
run_id = "146449_23152182305792_250918-212707"
seqfile = Path(os.environ.get("BIV4_TRAIN", w.ROOT/"data/bistpp_bivariate_4/train.pkl"))
checkpoint = Path(os.environ.get("BIV4_MODEL", w.ROOT/"data"/run_id/"models/saved_model"))
print("Training data",seqfile,"checkpoint",checkpoint)
print("Checkpoint SHA256",hashlib.sha256(checkpoint.read_bytes()).hexdigest())
with seqfile.open('rb') as stream:
    seq = pickle.load(stream)['train'][0]
t, xy, marks = sequence_arrays(seq, 2, 100.)
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.transforms import Bbox
from scipy.ndimage import maximum_filter

import torch
from evaluation.model_intensity import load_model
weights=torch.load(checkpoint,map_location="cpu",weights_only=True)
hidden=int(weights['layer_intensity.0.weight'].shape[1])
model,dims=load_model(checkpoint,dict(hidden_size=hidden,n_comps=3,spatial_npoints=40),
                      dict(num_event_types=2,pad_token_id=2))
params=sum(x.numel() for x in model.parameters() if x.requires_grad)
meta=f"Checkpoint {checkpoint}\nSHA256 {hashlib.sha256(checkpoint.read_bytes()).hexdigest()}\nDimensions {dims}\nTrainable parameters {params}\nTraining sequence 0, {len(t)} events\n"
print(meta)
if params!=82880:
    print("Note: arXiv v2 reports 82880 parameters for Biv 4.")
if len(t)<3 or not np.all(np.diff(t)>0) or t[-1]>=100:
    raise ValueError("Check the Biv 4 training sequence and horizon")

def biv4_reference(u, grid, times, coords, types):
    past=times<u
    dt=u-times[past]
    zero=types[past]==0
    a=np.where(zero,.15*(.5+dt)**(-1.3),.03*np.exp(-.3*dt))
    b=np.where(zero,.05*np.exp(-.2*dt)+.16*np.exp(-.8*dt),
               np.where(dt<=4,np.maximum(0.,np.sin(dt)/8),0.))
    distance=np.linalg.norm(grid[:,None,:]-coords[None,past,:],axis=2)
    return .1+np.exp(-2*distance)@np.column_stack([a,b])

stop=(100.+float(t[-1]))/2
q=t.astype(float)+np.minimum(1e-5,np.diff(np.r_[t,stop])/2)
np.testing.assert_array_equal(np.searchsorted(t,q)-1,np.arange(len(t)))
# The recurrent forward pass consumes all but its final token.
# Supply an unused endpoint before T to obtain the state after the final real event.
end=dict(seq[-1],time_since_start=stop,time_since_last_event=stop-float(t[-1]),
         location_from_last_event=[0.,0.])
# Use the original model evaluation path with the Biv 4 reference for this process only.
original=w.biv1_reference
try:
    w.biv1_reference=biv4_reference
    all_maps=w.calculate(seq+[end],model=model,queries=q)
    base=w.calculate(seq,model=model,queries=q[:-1])
finally:
    w.biv1_reference=original
for j,u in enumerate(q):
    np.testing.assert_allclose(all_maps[j,0].reshape(-1,2),biv4_reference(u,w.GRID,t,xy,marks),atol=1e-7)
np.testing.assert_allclose(all_maps[:-1],base,rtol=2e-5,atol=2e-6)
if not np.isfinite(all_maps).all():
    raise ValueError("Nonfinite map")
root=w.ROOT/'evaluation_results/biv4_all_events'
root.mkdir(parents=True,exist_ok=True)
run=Path(tempfile.mkdtemp(prefix=os.getenv('SLURM_JOB_ID','local')+'_',dir=root))
(run/'run_info.txt').write_text(meta)
out=run/'figures/biv4_all'
out.mkdir(parents=True)
np.savez_compressed(run/'maps.npz',times=q,true=all_maps[:,0],fitted=all_maps[:,1],
                    grid=w.GRID,event_times=t,xy=xy,marks=marks)
idx=np.arange(len(t)-2)[:,None]+np.arange(3)
queries=q[idx]
events=t[idx]
fields=all_maps[idx]
# Prioritize multiple true maxima, then large movements in the true peak.
chosen=[]
scores={}
for k in (0,1):
    b=all_maps[:,0,:,:,k]
    coords=w.GRID[b.reshape(len(t),-1).argmax(1)]
    shifts=np.r_[0,np.linalg.norm(np.diff(coords,axis=0),axis=1)]
    counts=np.array([(maximum_filter(m,3)==m).sum() for m in b])
    for wi,ix in enumerate(idx):
        scores[wi,k]=(int(counts[ix[1]]),float(shifts[ix[1:]].max()))
    picked=[]
    for wi in sorted(range(len(idx)),key=lambda i:scores[i,k],reverse=True):
        if any(abs(wi-j)<3 for j in picked): continue
        picked.append(wi)
        chosen.append((wi,k))
        if len(picked)==10: break
with open(run/'index.csv','w',newline='') as stream:
    wr=csv.writer(stream)
    wr.writerow(['page','start_index','type','t1','t2','t3','middle_true_maxima','max_shift','shortlisted'])
    for (wi,k),score in scores.items():
        wr.writerow([2*wi+k+1,wi,k,*events[wi],*score,int((wi,k) in chosen)])
full=PdfPages(run/'all_pairs.pdf')
short=PdfPages(run/'shortlist.pdf')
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
        heading=fig.suptitle(f'Biv 4   /   H={hidden}   /   Target type {k}   /   Events {wi}–{wi+2} (zero-based)')
        legend=fig.supxlabel("Circle: type 0     Triangle: type 1     Cross: latest event     Rounded times, evaluated immediately after each event",fontsize=10)
        margin=Bbox.from_extents(-.25,0,*fig.get_size_inches())
        full.savefig(fig,bbox_inches=margin)
        if (wi,k) in chosen:
            short.savefig(fig,bbox_inches=margin)
        heading.set_text('')
        legend.set_text('')
        fig.savefig(out/f'events_{wi:03d}_type{k}.pdf',bbox_inches=margin)
        plt.close(fig)
full.close()
short.close()
if len(list(out.glob('*.pdf')))!=2*len(idx): raise ValueError('Missing panels')
with zipfile.ZipFile(run.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
    for path in run.rglob('*'):
        if path.is_file(): archive.write(path,path.relative_to(run))
print('Saved',run.with_suffix('.zip'))

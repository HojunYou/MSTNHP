"""Post-event Biv 3 maps for the original training sequence."""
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
run_id = "131227_22617460385280_251015-131052"
seqfile = Path(os.environ.get("BIV3_TRAIN", w.ROOT/"data/bistpp_bivariate_3_1/train.pkl"))
checkpoint = Path(os.environ.get("BIV3_MODEL", w.ROOT/"checkpoints"/run_id/"models/saved_model"))
print("Training data",seqfile,"checkpoint",checkpoint)
print("Checkpoint SHA256",hashlib.sha256(checkpoint.read_bytes()).hexdigest())
with seqfile.open('rb') as stream:
    seq = pickle.load(stream)['train'][0]
t, xy, marks = sequence_arrays(seq, 2, 100.)
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.transforms import Bbox
from scipy.ndimage import maximum_filter

if len(t)!=93 or not np.all(np.diff(t)>1e-5) or t[-1]+1e-5>=100:
    raise ValueError("Expected original 93-event Biv 3 realization")
# Match all event times, locations and types against the archived manuscript sequence.
signature=hashlib.sha256(np.column_stack([t,xy,marks]).astype("<f4").tobytes()).hexdigest()
if signature != "ad0850057d073ae7c823b3c931bfd8f4997ae6092c9eeffad2a56fc8dfe788ed":
    raise ValueError("Unexpected training sequence. Use bistpp_bivariate_3_1/train.pkl.")

def biv3_reference(u, grid, times, coords, types):
    past=times<u
    same=types[past,None]==np.arange(2)
    var=np.where(same,.5,.25)
    weight=.1*np.exp(-.1*(u-times[past,None]))*np.where(same,.25,.1)/(2*np.pi*var)
    d2=((grid[:,None,:]-coords[None,past,:])**2).sum(axis=-1)
    return .1+(np.exp(-d2[:,:,None]/(2*var))*weight).sum(axis=1)

q=t.astype(float)+1e-5
# The recurrent forward pass consumes all but its final token.
# Supply an unused endpoint before T to obtain the state after the final real event.
end=dict(seq[-1],time_since_start=99.99,time_since_last_event=99.99-float(t[-1]),
         location_from_last_event=[0.,0.])
# Use the original model evaluation path with the Biv 3 reference for this process only.
original=w.biv1_reference
try:
    w.biv1_reference=biv3_reference
    all_maps=w.calculate(seq+[end],checkpoint,queries=q)
    base=w.calculate(seq,checkpoint,queries=q[:-1])
finally:
    w.biv1_reference=original
for j,u in enumerate(q):
    np.testing.assert_allclose(all_maps[j,0].reshape(-1,2),biv3_reference(u,w.GRID,t,xy,marks),atol=1e-7)
np.testing.assert_allclose(all_maps[:-1],base,rtol=2e-5,atol=2e-6)
if not np.isfinite(all_maps).all():
    raise ValueError("Nonfinite map")
root=w.ROOT/'evaluation_results/biv3_all_events'
root.mkdir(parents=True,exist_ok=True)
run=Path(tempfile.mkdtemp(prefix=os.getenv('SLURM_JOB_ID','local')+'_',dir=root))
out=run/'figures/biv3_all'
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
    # Include each window centered on a distinct pair, even when windows overlap.
    picked=[i-1 for i in range(1,len(t)-1) if counts[i]>1 and not (i==20 and k==1)]
    chosen.extend((i,k) for i in picked)
    for wi in sorted(range(len(idx)),key=lambda i:scores[i,k],reverse=True):
        if wi==19 and k==1: continue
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
        heading=fig.suptitle(f'Biv 3   /   Target type {k}   /   Events {wi}–{wi+2} (zero-based)')
        legend=fig.supxlabel("Circle: type 0     Triangle: type 1     Cross: latest event     Times rounded after evaluation at event time + 0.00001",fontsize=10)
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
if len(list(out.glob('*.pdf')))!=182: raise ValueError('Missing panels')
with zipfile.ZipFile(run.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
    for path in run.rglob('*'):
        if path.is_file(): archive.write(path,path.relative_to(run))
print('Saved',run.with_suffix('.zip'))

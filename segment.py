"""Homework 3: BSDS500 unsupervised image segmentation. Student ID VR565475."""
import argparse, json, random, time, platform
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import binary_dilation
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from skimage.color import rgb2lab
from skimage.transform import resize
from skimage.segmentation import find_boundaries
import matplotlib.pyplot as plt
import sklearn, scipy, skimage, PIL

SEED, K, MAX_SIDE, TOL = 565475, 8, 160, 2
def seed_all():
    random.seed(SEED); np.random.seed(SEED)

def load_pair(path, root, split):
    image=np.asarray(Image.open(path).convert("RGB"))
    gt=root/"groundTruth"/split/(path.stem+".mat")
    if not gt.exists(): raise FileNotFoundError(gt)
    mat=loadmat(gt,squeeze_me=True,struct_as_record=False)
    refs=[np.asarray(x.Segmentation,dtype=np.int32) for x in np.atleast_1d(mat["groundTruth"])]
    h,w=image.shape[:2]; scale=min(1.,MAX_SIDE/max(h,w))
    if scale<1:
        nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
        image=resize(image,(nh,nw),preserve_range=True,anti_aliasing=True).astype(np.uint8)
        refs=[resize(r,(nh,nw),order=0,preserve_range=True,anti_aliasing=False).astype(np.int32) for r in refs]
    return image,refs

def features(image, spatial, lam):
    lab=rgb2lab(image.astype(np.float32)/255.)
    lab[:,:,0]/=100.; lab[:,:,1]=(lab[:,:,1]+128)/255.; lab[:,:,2]=(lab[:,:,2]+128)/255.
    if not spatial: return lab.reshape(-1,3).astype(np.float32)
    h,w=image.shape[:2]; y,x=np.mgrid[0:h,0:w]
    xy=np.stack([x/max(w-1,1),y/max(h-1,1)],axis=-1)*lam
    return np.concatenate([lab,xy],axis=-1).reshape(-1,5).astype(np.float32)

def cluster(X, method):
    if method=="kmeans":
        m=KMeans(n_clusters=K,init="k-means++",n_init=5,max_iter=100,random_state=SEED)
    elif method=="minibatch":
        m=MiniBatchKMeans(n_clusters=K,init="k-means++",n_init=3,max_iter=100,batch_size=2048,random_state=SEED)
    else:
        m=GaussianMixture(n_components=K,covariance_type="diag",n_init=2,max_iter=100,reg_covar=1e-5,random_state=SEED)
    return m.fit_predict(X)

def miou_hungarian(pred,ref):
    p,r=np.unique(pred),np.unique(ref)
    inter=np.array([[np.count_nonzero((pred==a)&(ref==b)) for b in r] for a in p])
    rows,cols=linear_sum_assignment(-inter); scores=[]
    for i,j in zip(rows,cols):
        union=np.count_nonzero(pred==p[i])+np.count_nonzero(ref==r[j])-inter[i,j]
        scores.append(inter[i,j]/union if union else 0.)
    return float(np.mean(scores)) if scores else 0.

def boundary_f(pred,ref):
    a=find_boundaries(pred,mode="thick"); b=find_boundaries(ref,mode="thick")
    if not a.any() and not b.any(): return 1.
    if not a.any() or not b.any(): return 0.
    precision=np.count_nonzero(a & binary_dilation(b,iterations=TOL))/a.sum()
    recall=np.count_nonzero(b & binary_dilation(a,iterations=TOL))/b.sum()
    return float(2*precision*recall/max(precision+recall,1e-12))

def evaluate(pred,refs):
    vals=[(miou_hungarian(pred,r),adjusted_rand_score(r.ravel(),pred.ravel()),boundary_f(pred,r)) for r in refs]
    return np.mean(vals,axis=0).tolist()

def savefig(image,refs,pred,path,title):
    fig,ax=plt.subplots(1,3,figsize=(9,3))
    ax[0].imshow(image); ax[0].set_title("Input")
    ax[1].imshow(refs[0],cmap="nipy_spectral"); ax[1].set_title("Human reference")
    ax[2].imshow(pred,cmap="nipy_spectral"); ax[2].set_title(title)
    for a in ax:a.axis("off")
    fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/BSDS500")
    ap.add_argument("--split",choices=["train","val","test"],required=True)
    ap.add_argument("--lambda",dest="lam",type=float,default=.25)
    ap.add_argument("--output",default=".")
    ap.add_argument("--limit",type=int,default=None,help="process only the first N images (smoke test)")
    ap.add_argument("--force",action="store_true",help="allow overwriting an existing test result")
    a=ap.parse_args(); seed_all()
    root=Path(a.data); out=Path(a.output); (out/"figures").mkdir(parents=True,exist_ok=True); (out/"results").mkdir(exist_ok=True)
    # Safety guard: the held-out test split must be evaluated only once.
    if a.split=="test" and (out/"results"/"metrics_test.json").exists() and not a.force:
        raise SystemExit("results/metrics_test.json already exists: the test split must be run only once. Use --force only if the first run crashed.")
    images=sorted((root/"images"/a.split).glob("*.jpg"))
    if not images: raise RuntimeError("No JPG images found; check BSDS500 folder layout.")
    if a.limit: images=images[:a.limit]
    records=[]
    for n,path in enumerate(images,1):
        im,refs=load_pair(path,root,a.split)
        for spatial in (False,True):
            X=features(im,spatial,a.lam)
            for method in ("kmeans","minibatch","gmm"):
                t=time.perf_counter(); labels=cluster(X,method); elapsed=time.perf_counter()-t
                pred=labels.reshape(im.shape[:2]); m,ari,bf=evaluate(pred,refs)
                tag="color_xy" if spatial else "color"
                name=f"{a.split}_{path.stem}_{method}_{tag}"
                savefig(im,refs,pred,out/"figures"/(name+".png"),method+" "+tag)
                records.append(dict(image=path.name,method=method,features=tag,k_requested=K,
                    regions=int(np.unique(pred).size),runtime_seconds=elapsed,mIoU=m,ARI=ari,
                    boundary_F=bf,lambda_value=a.lam if spatial else None))
        print(f"{n}/{len(images)} processed: {path.name}")
    with open(out/"results"/f"metrics_{a.split}.json","w") as f: json.dump(records,f,indent=2)
    import pandas as pd
    df=pd.DataFrame(records)
    summary=df.groupby(["method","features"]).agg(images=("image","nunique"),mIoU=("mIoU","mean"),
        ARI=("ARI","mean"),boundary_F=("boundary_F","mean"),runtime_sec=("runtime_seconds","mean"),
        regions=("regions","mean")).reset_index()
    summary.to_csv(out/"results"/f"summary_{a.split}.csv",index=False)
    versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
        scipy=scipy.__version__,skimage=skimage.__version__,pillow=PIL.__version__)
    json.dump(versions,open(out/"results"/"environment.json","w"),indent=2)
    print(summary.to_string(index=False))
if __name__=="__main__": main()

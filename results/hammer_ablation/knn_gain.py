# kNN on relative channel amplitudes (dB) with per-channel gain jitter on the TRAINING features: how much position
# information is left in the amplitudes for a given gain_db_max
import json, numpy as np
from scipy import signal
from scipy.io import wavfile
ROOT="/home/m4rch0/marco/master/master_thesis/localization_algorithms"
sos=signal.butter(4,(850,2400),"bandpass",fs=7680,output="sos")
F,P,SP=[],[],[]
for s in ("training","validation","test"):
    d=json.load(open(f"{ROOT}/data/{s}/hammer/dataset.json"))
    for r in d["recordings"]:
        _,x=wavfile.read(f"{ROOT}/data/{s}/hammer/"+r["file"]); y=signal.sosfiltfilt(sos,x.T.astype(float),axis=1)
        for a in r["arrivals"]:
            if a-300<0 or a+600>y.shape[1]: continue
            rms=np.sqrt(np.mean(y[:,a-100:a+600]**2,axis=1)); db=20*np.log10(rms); F.append(db-db.max()); P.append(r["source_pos"][:2]); SP.append(s)
F,P,SP=np.array(F),np.array(P),np.array(SP)
rng=np.random.default_rng(0); tr=SP=="training"; te=SP=="test"
for g in (0,3,6,10,15,20):
    Ft=np.repeat(F[tr],10,0); Pt=np.repeat(P[tr],10,0)
    Ft=Ft+rng.uniform(-g,g,Ft.shape); Ft=Ft-Ft.max(1,keepdims=True)
    err=[]
    for f,p in zip(F[te],P[te]):
        k=np.argsort(((Ft-f)**2).sum(1))[:10]; err.append(np.linalg.norm(Pt[k].mean(0)-p))
    print(f"gain_db_max {g:2d}: test median {np.median(err):.2f} m")
print("always centre:", np.median(np.linalg.norm(P[te]-2,axis=1)).round(2))

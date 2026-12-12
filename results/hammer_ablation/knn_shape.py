# kNN (train -> test) on per-channel features WITHOUT relative amplitude and WITHOUT timing:
#  spec : log spectrum of the hit in 850-2400 Hz, 8 bands, each channel normalized to its own total energy
#  env  : envelope decay shape (energy in 4 consecutive 10 ms slices after the channel's own peak, normalized)
import json, numpy as np
from scipy import signal
from scipy.io import wavfile
ROOT="/home/m4rch0/marco/master/master_thesis/localization_algorithms"
FS=7680
sos=signal.butter(4,(850,2400),"bandpass",fs=FS,output="sos")
edges=np.geomspace(850,2400,9)
feats={"spec":[],"env":[]}; P=[]; SP=[]
for s in ("training","validation","test"):
    d=json.load(open(f"{ROOT}/data/{s}/hammer/dataset.json"))
    for r in d["recordings"]:
        _,x=wavfile.read(f"{ROOT}/data/{s}/hammer/"+r["file"]); x=x.T.astype(float); y=signal.sosfiltfilt(sos,x,axis=1)
        for a in r["arrivals"]:
            if a-300<0 or a+800>y.shape[1]: continue
            seg=x[:,a-100:a+600]*np.hanning(700); X=np.abs(np.fft.rfft(seg,2048,axis=1))**2; f=np.fft.rfftfreq(2048,1/FS)
            B=np.stack([X[:,(f>=lo)&(f<hi)].sum(1) for lo,hi in zip(edges[:-1],edges[1:])],1)   # (4, 8)
            B=10*np.log10(B/B.sum(1,keepdims=True)); feats["spec"].append(B.ravel())
            e=np.abs(signal.hilbert(y[:,a-100:a+800],axis=1))**2; E=[]
            for ch in range(4):
                k=int(np.argmax(e[ch])); sl=np.array([e[ch,k+i*77:k+(i+1)*77].sum() for i in range(4)]); E.append(10*np.log10(sl/sl[0]+1e-12))
            feats["env"].append(np.ravel(E)); P.append(r["source_pos"][:2]); SP.append(s)
P,SP=np.array(P),np.array(SP); tr,te=SP=="training",SP=="test"
for name in ("spec","env","spec+env"):
    F=np.hstack([np.array(feats[n]) for n in name.split("+")]); F=(F-F[tr].mean(0))/F[tr].std(0)
    err=[]
    for fv,p in zip(F[te],P[te]):
        k=np.argsort(((F[tr]-fv)**2).sum(1))[:10]; err.append(np.linalg.norm(P[tr][k].mean(0)-p))
    print(f"{name:<9} test median {np.median(err):.2f} m, P90 {np.percentile(err,90):.2f} m")

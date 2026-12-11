import json, sys, numpy as np
from collections import defaultdict
from scipy import signal
from scipy.io import wavfile
ROOT="/home/m4rch0/marco/master/master_thesis/localization_algorithms"
sys.path.insert(0, ROOT+"/results/floor_tests"); sys.path.insert(0, ROOT+"/results/hammer_speed")
from floor_tests import calibrate, predict, split_positions
from speed_fit import aic_onset, PAIRS
sos=signal.butter(4,(850,2400),"bandpass",fs=7680,output="sos")
tau,pos,recid,dist,raw=[],[],[],[],[]
for s in ("training","validation","test"):
    d=json.load(open(f"{ROOT}/data/{s}/hammer/dataset.json")); S=np.array(d["sensor_pos"])[:,:2]
    for r in d["recordings"]:
        fs,x=wavfile.read(f"{ROOT}/data/{s}/hammer/"+r["file"]); y=signal.sosfiltfilt(sos,x.T.astype(float),axis=1)
        p=np.array(r["source_pos"][:2])
        for a in r["arrivals"]:
            if a-300<0 or a+60>y.shape[1]: continue
            t=np.array([aic_onset(y[c,a-300:a+60]) for c in range(4)])/7680
            tau.append([t[j]-t[i] for i,j in PAIRS]); pos.append(p); recid.append(s+r["file"]); dist.append(np.linalg.norm(S-p,axis=1)); raw.append(r["raw_files"])
tau,pos,recid=np.array(tau),np.array(pos),np.array(recid)
m=calibrate(tau,pos,S,False,True); res=(tau-predict(pos,S,m))*1e3
byp=defaultdict(set)
for p,r in zip(map(tuple,pos),recid): byp[p].add(r)
print("raw_files example:", raw[0])
for p,rs in byp.items():
    if len(rs)<2: continue
    rs=sorted(rs); mr=[res[recid==r].mean(0) for r in rs]; sd=[res[recid==r].std(0).mean() for r in rs]
    print(p, rs, "n", [int((recid==r).sum()) for r in rs])
    for r,v,s_ in zip(rs,mr,sd): print("   mean res per pair [ms]", np.round(v,2), "within-rec std", round(s_,2))
    print("   RMS diff between the 2 recordings", round(float(np.sqrt(np.mean((mr[0]-mr[1])**2))),3), "ms")
# overall per-position residual RMS for comparison
P=sorted(byp); print("typical per-position mean residual RMS", round(float(np.median([np.sqrt(np.mean(res[np.all(pos==p,1)].mean(0)**2)) for p in P])),3))

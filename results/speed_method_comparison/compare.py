# Same 2417 hammer hits: AIC onset picker vs the estimators of nrf5340-ble-time-sync/imu_dataset (functions imported from
# calc_vel_threshold.py and calc_vel_onset.py; the CWT is rewritten with the same wavelet cmor1.5-1.0 at 7 frequencies).
import sys,json,types,numpy as np
from pathlib import Path
from scipy import signal
from scipy.io import wavfile
R=Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
sys.dont_write_bytecode=True
try: import pywt
except ImportError: sys.modules["pywt"]=types.ModuleType("pywt")
sys.path[:0]=[str(R/"results/hammer_speed"),str(R/"results/floor_tests"),str(R),str(R.parent/"nrf5340-ble-time-sync/imu_dataset")]
import calc_vel_onset as co, calc_vel_threshold as ct
from speed_fit import aic_onset,PAIRS
from floor_tests import calibrate,localize
FS=7680
freqs=np.array([350,450,550,900,1200,1700,2300.])
def cwt(x):  # |cmor1.5-1.0| at freqs, x (4,L)
    out=[]
    for f in freqs:
        s=FS/f; n=int(np.ceil(4*s)); t=np.arange(-n,n+1)/s
        psi=np.exp(-t**2/1.5)*np.exp(2j*np.pi*t)
        out.append(signal.fftconvolve(x,psi[None],mode="same",axes=1))
    return np.array(out)                # (F,4,L)
B={"300-700":(300,700),"850-2400":(850,2400)}
sos={k:signal.butter(4,b,"bandpass",fs=FS,output="sos") for k,b in B.items()}
T={};pos=[];spl=[]
seg=int(co.SEG_S*FS); w=slice(seg-int(co.PRE_S*FS),seg+int(co.POST_S*FS)+1)
for s in ("training","validation","test"):
    d=R/"data"/s/"hammer"; D=json.load(open(d/"dataset.json")); SP=np.array(D["sensor_pos"])[:,:2]
    for rec in D["recordings"]:
        x=wavfile.read(d/rec["file"])[1].T.astype(float); x-=x.mean(1,keepdims=True)
        yc={k:signal.sosfilt(v,x,axis=1) for k,v in sos.items()}; yz={k:signal.sosfiltfilt(v,x,axis=1) for k,v in sos.items()}
        for a in rec["arrivals"]:
            if a-seg-5<0 or a+seg+5>x.shape[1]: continue
            for k in B:
                for nm,y in (("causal",yc),("zerophase",yz)):
                    t=np.array([aic_onset(c) for c in y[k][:,a-300:a+60]])/FS
                    T.setdefault(f"AIC {nm} {k}",[]).append([t[j]-t[i] for i,j in PAIRS])
                ct.BAND=B[k]
                t=[]
                for c in range(4):
                    e,sg=ct.envelope(x[c],a,FS); t.append(ct.crossing(e,.2,sg,FS)[0])
                T.setdefault(f"user threshold 20% {k}",[]).append([t[j]-t[i] for i,j in PAIRS])
            C=cwt(x[:,a-seg:a+seg+1])
            for fi,f in enumerate(freqs):
                r=[]
                for i,j in PAIRS:
                    lag,q=co.envelope_delay(C[fi,i,w],C[fi,j,w],FS,5.66/co.V_MIN)
                    r.append(-lag if q>=co.R_MIN else np.nan)
                T.setdefault(f"user CWT envelope CC {f:.0f} Hz",[]).append(r)
            pos.append(rec["source_pos"][:2]); spl.append(s)
pos=np.array(pos); spl=np.array(spl); tr=spl=="training"; te=spl=="test"
dist=np.linalg.norm(pos[:,None]-SP[None],axis=2); dd=np.stack([dist[:,j]-dist[:,i] for i,j in PAIRS],1)
P=np.unique(pos,axis=0); ix=[np.all(pos==p,axis=1) for p in P]
print("n",len(pos)); import warnings; warnings.simplefilter("ignore")
print(f"{'method':<34} valid  spread  LSspeed  resid RMS/median  v=dd/delay (|dd|>2 m) p25/med/p75  test loc")
for n,t in T.items():
    t=np.array(t); ok=np.isfinite(t)
    sp=1e3*np.nanmedian([np.nanstd(t[k],axis=0) for k in ix])
    c=(dd[ok]**2).sum()/(dd[ok]*t[ok]).sum(); r=1e3*(t[ok]-dd[ok]/c)
    far=ok&(abs(dd)>2); v=dd[far]/t[far]
    full=ok.all(1); loc="-"
    if full[te].sum()>50:
        m=calibrate(t[tr&full],pos[tr&full],SP,False,False); e=np.linalg.norm(localize(t[te&full],SP,m)-pos[te&full],axis=1); loc=f"{np.median(e):.2f} m ({full[te].mean():.0%} hits)"
    print(f"{n:<34} {ok.mean():4.0%}  {sp:5.2f}  {c:7.0f}  {np.sqrt((r**2).mean()):5.2f}/{np.median(abs(r)):4.2f}  {np.percentile(v,25):6.0f}/{np.median(v):6.0f}/{np.percentile(v,75):6.0f}  wrong sign {np.mean(v<0):.0%}  {loc}",flush=True)

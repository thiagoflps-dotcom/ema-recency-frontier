"""H2 EXPLORATORY. Retrodiction (exploratory): simulate each fitted generator at 6/day with real masks, apply the
article-1 pipeline (moment refit + KF-vs-level score on test) at 6/day, C2 (beeps 2,4,6), C3 (3,6)."""
import json, sys, numpy as np
from pathlib import Path
from dynpsy.experiments import h1_empirical_kuczynski as k, h1_empirical_replication as rp, h1_counterfactual_design as cfd
fit=json.load(open("reports/h2_frequency/fit_rowland_train.json"))["fits"]; model=sys.argv[1]; reps=int(sys.argv[2])
p=fit[model]; rs,rf,vs,vf,R,Sb,tau=[p[x] for x in ("rho_s","rho_f","v_s","v_f","R","Sb","tau")]
S=rp.load_series(Path(sys.argv[3]),"0006_rowland")
ids=json.loads(Path("reports/h1_empirical_replication/0006_rowland/prediction.json").read_text())["ids"]
mu=float(np.mean([np.nanmean(S[i]) for i in ids]))
D={"6pd":(rp.DESIGNS["0006_rowland"],[1,2,3,4,5,6]),"C2":(cfd.DES["C2_3_per_day"],[2,4,6]),"C3":(cfd.DES["C3_2_per_day"],[3,6])}
def sim(n,rng):
    s=np.empty(n); f=np.empty(n); s[0]=rng.normal(0,np.sqrt(vs)) if vs>0 else 0; f[0]=rng.normal(0,np.sqrt(vf))
    for t in range(1,n):
        g=(1+tau) if t%6==0 else 1.0
        a1,a2=rs**g,rf**g
        s[t]=a1*s[t-1]+(rng.normal(0,np.sqrt(vs*(1-a1*a1))) if vs>0 else 0)
        f[t]=a2*f[t-1]+rng.normal(0,np.sqrt(vf*(1-a2*a2)))
    return s+f+rng.normal(0,np.sqrt(R),n)
def pipeline(series,des,ids_):
    mom=np.array([k.person_moments(series[i][k.segments(len(series[i]),des.split)[0]]) for i in ids_])
    q=k.decompose(mom)
    if not k.valid(q): return q["a"],np.nan
    gains=[]
    for i in ids_:
        y=series[i]; te=k.segments(len(y),des.split)[2]; fc=k.forecasts(y,q); g=[]
        for t in range(te.start,len(y)-1):
            if np.isnan(y[t+1]): continue
            g.append(k._gauss(y[t+1],*fc["kf"][t])-k._gauss(y[t+1],*fc["level"][t]))
        gains.append(np.mean(g))
    return q["a"],float(np.mean(gains))
rng=np.random.default_rng(20261206); out={kk:[] for kk in D}
elig={"6pd":ids}
for kk in ("C2","C3"): elig[kk]=json.loads(Path(f"reports/h1_counterfactual_design/{ {'C2':'C2_3_per_day','C3':'C3_2_per_day'}[kk]}/prediction.json").read_text())["ids"]
for r in range(reps):
    full={}
    for i in ids:
        y=S[i]; n=len(y); ys=mu+rng.normal(0,np.sqrt(Sb))+sim(n,rng); ys[np.isnan(y)]=np.nan; full[i]=ys
    for kk,(des,keep) in D.items():
        ser={i:full[i][np.isin(np.arange(len(full[i]))%6+1,keep)] for i in ids}
        out[kk].append(pipeline(ser,des,elig[kk]))
    print(r,{kk:np.round(v[-1],3).tolist() for kk,v in out.items()},flush=True)
summ={kk:{"a_mean":float(np.nanmean([x[0] for x in v])),"a_q":np.nanquantile([x[0] for x in v],[.025,.975]).tolist(),
 "gain_mean":float(np.nanmean([x[1] for x in v])),"gain_q":np.nanquantile([x[1] for x in v],[.025,.975]).tolist(),
 "frac_inadmissible":float(np.mean([np.isnan(x[1]) for x in v]))} for kk,v in out.items()}
print(json.dumps(summ,indent=1)); json.dump(summ,open(f"reports/h2_frequency/retro_{model}.json","w"),indent=1)

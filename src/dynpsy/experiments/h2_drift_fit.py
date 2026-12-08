"""H2 (article 2), EXPLORATORY on burned data (Rowland 0006 train segments, 6/day).
Pooled Gaussian ML (Kalman, person level as state) of three generators:
ar1slot (article-1 model), ar1clock (one AR in clock time, night gap tau), twoscale (slow+fast AR, night gap).
Drift variants: person level is a random walk (variance q_mu per night).
Usage: python -m dynpsy.experiments.h2_drift_fit DATA_0006_TSV"""
import json, math, sys, time, numpy as np
from pathlib import Path
from scipy.optimize import minimize
from dynpsy.experiments import h1_empirical_kuczynski as k, h1_empirical_replication as rp
pred=json.loads(Path("reports/h1_empirical_replication/0006_rowland/prediction.json").read_text())
ids=pred["ids"]; S=rp.load_series(Path(sys.argv[1]),"0006_rowland")
d=rp.DESIGNS["0006_rowland"]
TR=[S[i][k.segments(len(S[i]),d.split)[0]] for i in ids]
mu0=float(np.mean([np.nanmean(y) for y in TR]))

def unpack(th, model):
    rs,rf=1/(1+np.exp(-th[0])),1/(1+np.exp(-th[1]))
    qmu=np.exp(th[7]) if len(th)>7 else 0.0
    vs,vf,R,Sb=np.exp(th[2:6]); tau=np.exp(th[6])
    if model=="ar1slot": vs=0.0; tau=0.0
    if model in ("ar1clock","ar1clock_drift"): vs=0.0
    return rs,rf,vs,vf,R,Sb,tau,qmu

def nll(th, model, series, per=6):
    rs,rf,vs,vf,R,Sb,tau,qmu=unpack(th,model)
    Fd=np.diag([1,rs,rf]); Qd=np.diag([0,vs*(1-rs**2),vf*(1-rf**2)])
    rsn,rfn=rs**(1+tau),rf**(1+tau)
    Fn=np.diag([1,rsn,rfn]); Qn=np.diag([qmu,vs*(1-rsn**2),vf*(1-rfn**2)])
    h=np.ones(3); tot=0.0
    for y in series:
        x=np.array([mu0,0,0.]); P=np.diag([Sb,vs,vf])
        for t in range(len(y)):
            if t>0:
                F,Q=(Fn,Qn) if t%per==0 else (Fd,Qd)
                x=F@x; P=F@P@F.T+Q
            if not np.isnan(y[t]):
                v=h@P@h+R; e=y[t]-h@x; tot+=0.5*(math.log(2*math.pi*v)+e*e/v)
                kg=P@h/v; x=x+kg*e; P=P-np.outer(kg,h@P)
    return tot
res={}
for model,th0 in [("ar1clock_drift",[1.0495548866544118, 1.4313535834229878, 2.8538200576025803, 5.370410840928635, 5.3522793441906025, 5.191381562116352, 1.134396252347572, 0.0]),("twoscale_drift",[3.311500751569505, 0.49317991561642677, 4.40272899187017, 5.184864403369517, 5.176919547954082, 5.118680976284454, 1.4335439200426996, 0.0])]:
    t0=time.time()
    r=minimize(nll,np.array(th0,float),args=(model,TR),method="Nelder-Mead",options={"maxiter":3000,"xatol":1e-4,"fatol":1e-3})
    p=unpack(r.x,model); kpar={"ar1clock_drift":7,"twoscale_drift":8}[model]
    res[model]={"nll":r.fun,"aic":2*r.fun+2*kpar,"rho_s":p[0],"rho_f":p[1],"v_s":p[2],"v_f":p[3],"R":p[4],"Sb":p[5],"tau":p[6],"q_mu_per_night":p[7],"th":r.x.tolist()}
    print(model, round(time.time()-t0), json.dumps({kk:round(v,4) for kk,v in res[model].items() if kk!="th"}),flush=True)
json.dump(res,open("reports/h2_frequency/fit_rowland_train_drift.json","w"),indent=1)

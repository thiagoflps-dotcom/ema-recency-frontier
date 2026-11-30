import numpy as np
from scipy.linalg import solve_discrete_lyapunov
sig=lambda u:1/(1+np.exp(-u))
tau=np.array([.5,1.5,2.5,3.5])
def probs(x,lam):
    F=sig(tau[None,:]-lam*np.atleast_1d(x)[:,None])
    F=np.hstack([np.zeros((len(F),1)),F,np.ones((len(F),1))]); return np.diff(F,axis=1),F
def fisher(x,lam):
    p,F=probs(x,lam); g=F*(1-F); return lam**2*np.sum(np.diff(g,axis=1)**2/np.maximum(p,1e-300),axis=1)
xs=np.linspace(0,1,11)
for lam in (4,8,16):
    I=fisher(xs,lam); print("lam",lam,"I",np.round(I,2)); print("   sqrtR",np.round(1/np.sqrt(I),3))
    xx=np.linspace(0,1,1001); print("   mean I over U[0,1]",fisher(xx,lam).mean(), "over [.2,.8]",fisher(np.linspace(.2,.8,601),lam).mean())
# exact MI check: y ordinal, x~N(mu,s2)
def mi(mu,s,lam,J=1):
    z,w=np.polynomial.hermite_e.hermegauss(60); w=w/w.sum(); x=mu+s*z
    p,_=probs(x,lam)
    if J==1:
        pm=w@p; return np.sum(w[:,None]*p*np.log(p/pm))
print("MI check exact vs 0.5ln(1+s2 I) vs 0.5 s2 I")
for mu in (.3,.5,.7):
  for s in (.014,.042,.084,.15):
    I=fisher(mu,4)[0]; print(mu,s,"%.3e %.3e %.3e"%(mi(mu,s,4),.5*np.log(1+s*s*I),.5*s*s*I))
M=np.array([[.7,0,0,0,0],[.12,.6,0,0,0],[0,.15,.65,0,0],[.1,0,0,.7,0],[.06,.05,.1,.18,.85]])
def scalar_gain(a,snr,h,m=0.,n=20000,seed=0):
    # s_w^2=1, R=1/snr ; MC Riccati with Bernoulli obs
    R=1/snr; q=1-a*a; rng=np.random.default_rng(seed); P=1.; acc=0
    obs=rng.random(n)>=m
    for o in obs:
        Pp=a*a*P+q; P=Pp*R/(Pp+R) if o else Pp; acc+=P
    Pbar=acc/n
    rho2=a**(2*h)*(1-Pbar)/(1+R); return -.5*np.log(1-rho2)
from scipy.optimize import brentq
print("frontier SNR* (g=1e-3)")
for m in (0,.3):
  for a in (.35,.6,.65,.7,.85):
    for h in (1,7):
        f=lambda ls: scalar_gain(a,np.exp(ls),h,m,4000)-1e-3
        try: s=np.exp(brentq(f,np.log(1e-4),np.log(1e6)))
        except Exception: s=np.inf
        approx=np.sqrt(2e-3*(1-a*a)/(1-m))/a**h
        print(m,a,h,"SNR*=%.4g lowSNR approx %.4g  max gain(SNR=inf)=%.3e"%(s,approx,-.5*np.log(1-a**(2*h))))
Ibar=fisher(np.array([.5]),4)[0]; Imean=fisher(np.linspace(.2,.8,601),4).mean()
print("I(.5)",Ibar,"Imean",Imean)
for sg in (.01,.03,.06):
    S=solve_discrete_lyapunov(M,sg**2*np.eye(5)); sw=np.sqrt(np.diag(S))
    print("sigma",sg,"s_w exact",np.round(sw,4),"scalar",np.round(sg/np.sqrt(1-np.diag(M)**2),4))
    for I in (Imean,):
      R=1/I
      for m in (0,.3):
        # multivariate KF steady state with R/(1-m)
        Re=R/(1-m)*np.eye(5); P=S.copy()
        for _ in range(3000):
            Pp=M@P@M.T+sg**2*np.eye(5); K=Pp@np.linalg.inv(Pp+Re); P=(np.eye(5)-K)@Pp
        for h in (1,7):
            Mh=np.linalg.matrix_power(M,h); dV=np.diag(Mh@(S-P)@Mh.T)
            gmv=-.5*np.log(1-dV/(np.diag(S)+R))
            gsc=[scalar_gain(M[i,i],S[i,i]/R,h,m,4000) for i in range(5)]
            print("  m",m,"h",h,"SNR",np.round(np.diag(S)/R,4),"gain mv",np.array2string(gmv,precision=2),"scalar",np.array2string(np.array(gsc),precision=2))
# loading x items scaling at sigma grid, domain T (a=.7) and F(.85), x=0.5 and x-avg
print("v3 grid: gain h=1,m=0, scalar; rows loading, cols J")
for sg in (.03,.06):
  for a in (.7,.85):
    sw2=sg**2/(1-a*a)
    for xname,xr in (("x=.5",np.array([.5])),("x=.3",np.array([.3])),("x=.8",np.array([.8]))):
      for lam in (4,8,16):
        I=fisher(xr,lam).mean()
        print(sg,a,xname,lam,"I=%.2f"%I,["%.2e"%scalar_gain(a,sw2*I*J,1,0,2000) for J in (1,3,5)])

#!/usr/bin/env python3
"""Fresh finite-time numerical reproduction, ideal models only; not certified safety."""
from pathlib import Path
from itertools import combinations
from math import comb, factorial, pi
import csv,json,sys
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parents[1]/'results'; OUT.mkdir(exist_ok=True)
C=np.array([[3.,1.,0.],[3.,-.5,np.sqrt(3)/2],[3.,-.5,-np.sqrt(3)/2]])
SUBS=[I for j in range(1,4) for I in combinations(range(3),j)]
def name(I): return ''.join(str(i+1) for i in I)
class Hull:
    def __init__(self,centers):
        self.faces=[]
        for j in range(1,len(centers)+1):
            for I in combinations(range(len(centers)),j):
                a=centers[list(I)]; b=a[0]; V=(a[1:]-b).T
                P=np.linalg.pinv(V) if j>1 else np.zeros((0,3))
                self.faces.append((b,V,P))
    def project(self,p):
        best=None;dist=np.inf
        for b,V,P in self.faces:
            w=P@(p-b)
            if min(1-w.sum(), min(w,default=1.)) < -1e-10: continue
            o=b+V@w; d=np.dot(p-o,p-o)
            if d<dist:best=o;dist=d
        return best,dist
def psi(jets,cs,r,k,R2=2.):
    q=jets[0]-cs; hs=[np.sum(q*q,axis=1)-R2]
    for l in range(1,r):
        val=2*q@jets[l]
        for j in range(1,l): val+=comb(l,j)*np.dot(jets[j],jets[l-j])
        hs.append(val)
    return np.stack([sum(comb(l,j)*k**(l-j)*hs[j] for j in range(l+1)) for l in range(r)])
def model(r,k,I,R2=2.):
    centers=C[list(I)]; hull=Hull(centers)
    coeff=[comb(r,j)*k**(r-j) for j in range(r)]
    terms=[(comb(r,l)*k**(r-l)*comb(l,j),j,l-j) for l in range(2,r+1) for j in range(1,l)]
    def u(jets):
        p=jets[0]; nom=-np.asarray(coeff)@jets
        cross=sum(c*np.dot(jets[j],jets[l]) for c,j,l in terms)
        D=(k**r*(np.dot(p,p)-(10-R2))-cross)/2
        if D<=0:return nom
        o,d=hull.project(p)
        if d<1e-12: raise RuntimeError('center hull singularity')
        return nom+D*(p-o)/d
    def rhs(t,state):
        jets=state.reshape(r,3)
        return np.vstack((jets[1:],u(jets))).ravel()
    return rhs,u
# Independent SLSQP QP comparison, strictly safe states.
rng=np.random.default_rng(20261128); maxerr=0; count=0
for I in SUBS:
    rhs,u=model(1,1,I); cs=C[list(I)]; tested=0
    while tested<20:
        p=rng.uniform(-6,6,3); q=p-cs; h=np.sum(q*q,axis=1)-2
        if np.any(h<0):continue
        ref=u(p.reshape(1,3)); res=minimize(lambda v:np.dot(v+p,v+p)/2, np.zeros(3), jac=lambda v:v+p,method='SLSQP', constraints=[{'type':'ineq','fun':lambda v:2*q@v+h,'jac':lambda v:2*q}], options={'ftol':1e-12,'maxiter':200})
        if not res.success and np.max(np.abs(ref-res.x))>1e-7: raise RuntimeError(res.message)
        maxerr=max(maxerr,float(np.linalg.norm(ref-res.x)));tested+=1;count+=1
print(f'QP comparison: {count} cases, max norm difference {maxerr:.3e}',flush=True)
summary=[]; traces=[]
for r in [1,2,4,5]:
    k=1. if r<=2 else .5; x0=5. if r<=2 else 4.05
    tf=30. if r==1 else 40. if r==2 else 100.
    t=np.linspace(0,tf,1001); init=np.zeros((r,3));init[0,0]=x0
    fig,ax=plt.subplots(figsize=(7.2,4.3))
    for I in SUBS:
        rhs,u=model(r,k,I); cs=C[list(I)]
        sol=solve_ivp(rhs,(0,tf),init.ravel(),rtol=1e-10,atol=1e-12,method='DOP853',t_eval=t,max_step=.4)
        if not sol.success:raise RuntimeError(sol.message)
        states=sol.y.T.reshape(-1,r,3); p=states[:,0,:]; h=np.sum((p[:,None,:]-cs[None,:,:])**2,axis=2)-2
        minpsi=min(float(np.min(psi(state,cs,r,k))) for state in states)
        inputs=np.array([u(s) for s in states]); norms=np.linalg.norm(p,axis=1)
        diff=None; cross=None
        if len(I)==3:
            expected=3+np.sqrt(1+((x0-3)**2-1)*np.exp(-k*t)*sum((k*t)**j/factorial(j) for j in range(r)))
            diff=float(np.max(np.abs(p[:,0]-expected)))
            sol2=solve_ivp(rhs,(0,tf),init.ravel(),rtol=2e-10,atol=2e-12,method='Radau',t_eval=t,max_step=.5)
            assert sol2.success
            cross=float(np.max(np.abs(sol2.y-sol.y)))
        summary.append({'r':r,'k':k,'I':name(I),'x0':x0,'T':tf,'final_position_norm':float(norms[-1]),'min_h_sample':float(np.min(h)),'min_psi_sample':minpsi,'max_input_norm_sample':float(np.max(np.linalg.norm(inputs,axis=1))),'axis_exact_error':diff,'Radau_max_abs_difference':cross})
        ax.plot(t,norms,label=f'I={name(I)}',lw=2 if len(I)==3 else .9,linestyle='-' if len(I)==3 else '--')
        for tt,ss,uu,hh in zip(t,states,inputs,h):
            row={'r':r,'I':name(I),'t':tt,'px':ss[0,0],'py':ss[0,1],'pz':ss[0,2],'norm_p':np.linalg.norm(ss[0]),'min_enabled_h':min(hh),'ux_highest':uu[0],'uy_highest':uu[1],'uz_highest':uu[2]}
            for j in range(1,5):
                for d,axis in enumerate('xyz'):row[f'p{j}_{axis}']=ss[j,d] if j<r else ''
            traces.append(row)
        print(f'r={r} I={name(I)}: final={norms[-1]:.8g}, min enabled h sample={np.min(h):.3e}',flush=True)
    ax.set(xlabel='Time',ylabel='Distance to target',title=f'Spherical CBF, direct order {r} (ideal model)');ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(OUT/f'spheres_r{r}.png',dpi=180);plt.close(fig)
for file,rows in [('spherical_summary.csv',summary),('spherical_trajectories.csv',traces)]:
    with open(OUT/file,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Interior periodic construction: numerical illustration for m=3.
# FFT approximate periodic q, no outer disk patch needed for these trajectories.
m=3;K=64;a=100.;A0=m-1.5;N=8192
ang=2*pi*np.arange(N)/N;width=.8*pi/m
def rawB(t):
    z=((np.asarray(t)+pi)%(2*pi)-pi)/width
    return np.exp(-1/np.maximum(1-z*z,1e-12))*(np.abs(z)<1)
normal=float(rawB(ang).mean())
def B(t):return rawB(t)/normal
freq=np.fft.fftfreq(N,1/N)
qbase=np.fft.ifft(np.fft.fft(1-B(ang))/(1+1j*K*freq)).real
qfn=CubicSpline(np.r_[ang,2*pi],np.r_[qbase,qbase[0]],bc_type='periodic')
def chi(s):
    z=(s-1/16)/(1/4-1/16)
    if z<=0:return 0.,0.
    if z>=1:return 1.,0.
    aa=np.exp(-1/z);bb=np.exp(-1/(1-z));v=aa/(aa+bb)
    return v, v*(1-v)*(1/z**2+1/(1-z)**2)/(1/4-1/16)
def radial(t,state,I):
    s=float(state[0]); ch,chd=chi(s); phase=(K*t-2*pi*np.array(I)/m)%(2*pi)
    den=1+chd*qfn(phase)
    assert np.min(den)>0
    L=-(A0+s+ch*(1-B(phase)))/den
    return [max(-2*a*s,float(np.max(L)))]
Ball=sum(B(ang-2*pi*i/m) for i in range(m)); ssstar=.5+np.fft.ifft(np.fft.fft(Ball-m)/(1+1j*K*freq)).real
sfn=CubicSpline(np.r_[ang,2*pi],np.r_[ssstar,ssstar[0]],bc_type='periodic');assert np.min(ssstar)>.25
T=6.;t=np.linspace(0,T,2401);rows=[];fig,ax=plt.subplots(figsize=(7.2,4.3));period=2*pi/K
for j in range(1,m+1):
    for I in combinations(range(m),j):
        def near_origin(t,y): return y[0]-.001
        near_origin.terminal=True; near_origin.direction=-1
        sol=solve_ivp(lambda t,y:radial(t,y,I),(0,T),[.6],dense_output=True,events=near_origin,max_step=period/20,rtol=2e-9,atol=1e-11,method='DOP853');assert sol.success
        # At s=.001, chi=0 and the nominal rate -2*a*s is feasible. Continue exactly.
        stop=sol.t[-1]; s=sol.sol(np.minimum(t,stop))[0]
        if stop<T: s[t>stop]=sol.y[0,-1]*np.exp(-2*a*(t[t>stop]-stop))
        ax.plot(t,s,lw=2 if j==m else .9,label=name(I))
        print('Periodic m=3 subset',name(I),'s_final',s[-1],flush=True)
        for tt,val in zip(t,s):rows.append({'I':name(I),'t':tt,'s':val,'periodic_s_star':float(sfn((K*tt)%(2*pi))) if j==m else ''})
        if j==m: print('Full s* numerical range',ssstar.min(),ssstar.max(),'cycle analytic-linear solution error',np.max(np.abs(s-(sfn((K*t)%(2*pi))+(.6-sfn(0))*np.exp(-t)))),flush=True)
ax.set(xlabel='Time',ylabel='Squared radius s',title='Interior periodic construction (m=3)');ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(OUT/'arbitrary_order_cycle_m3.png',dpi=180);plt.close(fig)
with open(OUT/'arbitrary_order_cycle_m3.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
meta={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'seed':20261128,'QP_cases':count,'QP_max_norm_difference':maxerr,'ODE_methods':['DOP853','Radau for full sets'],'periodic_demo':{'m':m,'K':K,'a':a,'grid':N,'max_abs_q':float(np.max(np.abs(qbase))),'s_star_min':float(ssstar.min()),'s_star_max':float(ssstar.max()),'scope':'internal region only; outer disks proof is analytic, not simulated'},'warning':'finite time, sampled safety only; no hardware/model interval certification'}
(OUT/'run_metadata.json').write_text(json.dumps(meta,indent=2))
print('NUMERICAL RUNS COMPLETED; see CSV for actual numerical outcomes.',flush=True)

"""Reproducible spectral solvers for the revision experiments.

No Mittag-Leffler fallback is used. ``ml_negative`` is an independently
written negative-real-axis specialization of Garrappa's 2015
optimal-parabolic-contour (OPC) algorithm, DOI:10.1137/140971191. For
0<alpha<1, beta=gamma=1 and negative real arguments there are no poles in
the admissible sectors and only the right-unbounded region with p=0 remains.
No third-party MATLAB source is required by this module.
"""
from dataclasses import dataclass, replace
from pathlib import Path
from functools import lru_cache
import json, time
import numpy as np
from scipy.fft import dst, idst, rfft, irfft, next_fast_len
from scipy.special import gamma

BASE=Path(__file__).resolve().parent

@dataclass
class Config:
    L:float=2*np.pi
    T:float=1.0
    t0:float=.5
    r:float=1.5
    Nx:int=1001
    Nmodes:int=100
    Nt:int=80
    inverse_tol:float=1e-9
    inverse_maxiter:int=60

@dataclass
class Example:
    number:int
    rho:float=.01
    p:float=4.
    E:float=1.
    def phi(self,x):
        if self.number==1:return np.sin(x)+.35*np.sin(2*x)
        if self.number==2:return .35*np.maximum(0,np.minimum(x-np.pi/2,3*np.pi/2-x))
        return .75*np.exp(-(x-np.pi)**2/.55)*np.sin(x)
    def f(self,x):
        if self.number==1:return .55*np.sin(2*x)+.18*np.sin(3*x)
        if self.number==2:return .45*np.maximum(0,np.minimum(x-np.pi/2,3*np.pi/2-x))
        return .55*np.exp(-(x-.85*np.pi)**2/.35)+.32*np.exp(-(x-1.45*np.pi)**2/.22)
    def G(self,u):
        if self.number==1:return u*u/(1+u*u)
        if self.number==2:return np.sin(u)
        return u/(1+u*u)

def example(number,rho=.01):
    if number==1:
        E=max(np.sqrt(np.pi*(.55**2*4**4+.18**2*9**4)),
              np.sqrt(np.pi*(1+.35**2*4**4)))
        return Example(number,rho,4.,float(E))
    if number==2:return Example(number,rho,1.,float(.45*np.sqrt(np.pi)))
    # Nonzero endpoint traces of the source preclude p>=1/2. E=5 is a
    # conservative BV/Fourier-coefficient bound for p=1/4, not a truncated
    # high-order norm of this profile. The profile is not altered.
    return Example(number,rho,.25,5.)

@lru_cache(maxsize=1)
def _opc_nodes():
    logeps=np.log(1e-15); loground=np.log(np.finfo(float).eps)
    phibar=.01
    N=int(np.ceil(phibar/np.pi*(1-1.5*logeps/phibar+np.sqrt(1-2*logeps/phibar))))
    A=np.pi*N/phibar
    sqmu=np.sqrt(phibar)*abs(4-A)/abs(7-np.sqrt(1+12*A))
    mu=sqmu*sqmu
    h=(-3*A-2+2*np.sqrt(1+12*A))/(4-A)/N
    threshold=logeps-loground
    if mu>threshold:
        mu=threshold
        w=np.sqrt(loground/(loground-logeps))
        N=int(np.ceil(w*logeps/(2*np.pi*(-1))))
        h=np.sqrt(loground/(loground-logeps))/N
    u=h*np.arange(-N,N+1)
    z=mu*(1+1j*u)**2
    dz=-2*mu*u+2j*mu
    return z,np.exp(z)*dz*h/(2*np.pi*1j)

def ml_negative(alpha,x):
    """E_{alpha,1}(-x), x>=0, using OPC only; absolute target 1e-15."""
    if not 0<alpha<1:raise ValueError('OPC specialization requires 0<alpha<1')
    x=np.asarray(x,dtype=float)
    if np.any(x<0):raise ValueError('negative x')
    z,c=_opc_nodes(); za=z**alpha
    flat=x.ravel(); y=np.empty_like(flat)
    # Chunking bounds temporary complex arrays for fine kernel tables.
    for j in range(0,flat.size,16384):
        xx=flat[j:j+16384]
        y[j:j+16384]=np.real(np.sum((c*z**(alpha-1))[:,None]/(za[:,None]+xx[None,:]),axis=0))
    y[flat==0]=1.
    if not np.all(np.isfinite(y)) or np.any(y<-2e-14) or np.any(y>1+2e-14):
        raise FloatingPointError('OPC produced invalid value; no clipping/fallback allowed')
    return y.reshape(x.shape)

@dataclass
class Kernels:
    alpha:float
    A:np.ndarray
    B:np.ndarray
    W:np.ndarray
    kappa:np.ndarray
    lam:np.ndarray
    a:np.ndarray
    t:np.ndarray

def kernels(alpha,Nmodes,Nt,L=2*np.pi,T=1.,r=1.5,cache_dir=None):
    path=None
    if cache_dir is not None:
        d=Path(cache_dir);d.mkdir(parents=True,exist_ok=True)
        path=d/f'kernel_a{alpha:g}_n{Nmodes}_nt{Nt}_L{L:.9g}_T{T:g}_r{r:g}_opc.npz'
        if path.exists():
            q=np.load(path);return Kernels(alpha,*(q[k] for k in ['A','B','W','kappa','lam','a','t']))
    t=np.linspace(0,T,Nt+1);lam=(np.arange(1,Nmodes+1)*np.pi/L)**2;a=r*r+lam
    A=ml_negative(alpha,a[:,None]*t[None,:]**alpha)
    B=(1-A)/a[:,None]
    W=(A[:,:-1]-A[:,1:])/a[:,None]
    # kappa at t0 is configured by inverse(), not baked into cached kernels.
    kappa=np.zeros((4,Nmodes))
    K=Kernels(alpha,A,B,W,kappa,lam,a,t)
    if path is not None:np.savez_compressed(path,A=A,B=B,W=W,kappa=kappa,lam=lam,a=a,t=t)
    return K

def kappas(K,t0):
    idx=int(np.argmin(abs(K.t-t0)))
    if abs(K.t[idx]-t0)>1e-12:raise ValueError('observation time must be on grid')
    A0,AT=K.A[:,idx],K.A[:,-1];B0,BT=K.B[:,idx],K.B[:,-1]
    den=A0-AT
    if np.any(den<=0):raise FloatingPointError('nonpositive spectral separation')
    # Exactly the signed kappas of the supplied MATLAB program.
    return np.array([den/(K.a*A0),-den/(K.a*AT),-den/(K.a*B0),den/(K.a*BT)])

def grid(cfg):return np.linspace(0,cfg.L,cfg.Nx)

def project(y,L,Nmodes):
    """Composite-trapezoidal normalized sine coefficients (DST-I)."""
    y=np.asarray(y);M=y.shape[0]-1
    return (L/M)*np.sqrt(2/L)*dst(y[1:-1],type=1,axis=0)[:Nmodes]/2

def synthesize(c,L,Nx):
    c=np.asarray(c);one=c.ndim==1
    if one:c=c[:,None]
    M=Nx-1
    padded=np.zeros((M-1,c.shape[1]));padded[:c.shape[0]]=M*np.sqrt(2/L)*c
    interior=idst(padded,type=1,axis=0)
    result=np.vstack([np.zeros((1,c.shape[1])),interior,np.zeros((1,c.shape[1]))])
    return result[:,0] if one else result

def l2(y,L):
    y=np.asarray(y)
    return np.sqrt((L/(y.shape[0]-1))*(np.sum(abs(y[1:-1])**2,axis=0)+.5*abs(y[0])**2+.5*abs(y[-1])**2))

def nonlinear_coeff(U,ex,cfg,K):
    return ex.rho*project(ex.G(U),cfg.L,cfg.Nmodes)/(1+K.lam[:,None] if U.ndim==2 else 1+K.lam)

def memory(U,ex,cfg,K):
    F=nonlinear_coeff(U,ex,cfg,K)
    nf=next_fast_len(2*cfg.Nt-1)
    N=np.zeros_like(F)
    N[:,1:]=irfft(rfft(K.W,nf,axis=1)*rfft(F[:,:-1],nf,axis=1),nf,axis=1)[:,:cfg.Nt]
    return N

def forward(ex,cfg,K):
    """Causal solution of the original left-endpoint product-integration scheme."""
    tic=time.perf_counter();x=grid(cfg)
    ph=project(ex.phi(x),cfg.L,cfg.Nmodes);f=project(ex.f(x),cfg.L,cfg.Nmodes)
    C=np.zeros((cfg.Nmodes,cfg.Nt+1));Fc=np.zeros_like(C)
    C[:,0]=ph
    U=np.zeros((cfg.Nx,cfg.Nt+1));U[:,0]=synthesize(ph,cfg.L,cfg.Nx)
    Fc[:,0]=nonlinear_coeff(U[:,0],ex,cfg,K)
    for m in range(1,cfg.Nt+1):
        N=np.sum(K.W[:,:m]*Fc[:,m-1::-1],axis=1)
        C[:,m]=K.A[:,m]*ph+K.B[:,m]*f+N
        U[:,m]=synthesize(C[:,m],cfg.L,cfg.Nx)
        Fc[:,m]=nonlinear_coeff(U[:,m],ex,cfg,K)
    return U,{'seconds':time.perf_counter()-tic,'scheme':'causal left product integration','coeff':C}

def inverse(g,h,ex,cfg,K,mu,eta=None,method='component',cutoff=None):
    tic=time.perf_counter();eta=mu if eta is None else eta
    kap=kappas(K,cfg.t0);i0=int(round(cfg.t0/cfg.T*cfg.Nt))
    gc=project(g,cfg.L,cfg.Nmodes);hc=project(h,cfg.L,cfg.Nmodes)
    U=np.zeros((cfg.Nx,cfg.Nt+1));C=np.zeros((cfg.Nmodes,cfg.Nt+1));converged=False
    for it in range(1,cfg.inverse_maxiter+1):
        N=np.zeros_like(C) if method=='linear' else memory(U,ex,cfg,K)
        gt=gc-N[:,i0];ht=hc-N[:,-1]
        if method=='joint':
            b0,bt,a0,at=K.B[:,i0],K.B[:,-1],K.A[:,i0],K.A[:,-1]
            bb=b0*b0+bt*bt+mu;aa=a0*a0+at*at+eta;ba=b0*a0+bt*at
            rf=b0*gt+bt*ht;rp=a0*gt+at*ht;det=bb*aa-ba*ba
            f=(aa*rf-ba*rp)/det;ph=(bb*rp-ba*rf)/det
        elif method=='cutoff':
            f=ht/kap[0]+gt/kap[1];ph=ht/kap[2]+gt/kap[3]
            f[cutoff:]=0;ph[cutoff:]=0
        else:
            f=kap[0]/(kap[0]**2+mu)*ht+kap[1]/(kap[1]**2+mu)*gt
            ph=kap[2]/(kap[2]**2+eta)*ht+kap[3]/(kap[3]**2+eta)*gt
        Cnew=K.A*ph[:,None]+K.B*f[:,None]+N
        Unew=synthesize(Cnew,cfg.L,cfg.Nx)
        err=np.sqrt(np.sum((Cnew-C)**2))/(np.sqrt(np.sum(C*C))+np.finfo(float).eps)
        C=Cnew;U=Unew
        if err<cfg.inverse_tol:
            converged=True;break
    N=np.zeros_like(C) if method=='linear' else memory(U,ex,cfg,K)
    gt=gc-N[:,i0];ht=hc-N[:,-1]
    rhoF=np.linalg.norm(kap[1]*f-(kap[1]/kap[0])*ht-gt)
    rhoPhi=np.linalg.norm(kap[2]*ph-ht-(kap[2]/kap[3])*gt)
    rd=float(np.hypot(l2(U[:,i0]-g,cfg.L),l2(U[:,-1]-h,cfg.L)))
    rec={'f':synthesize(f,cfg.L,cfg.Nx),'phi':synthesize(ph,cfg.L,cfg.Nx),'U':U,
         'fcoef':f,'phicoef':ph,'rhoF':rhoF,'rhoPhi':rhoPhi,'data_residual':rd}
    info={'seconds':time.perf_counter()-tic,'iter':it,'relative_change':err,'converged':converged}
    return rec,info

def choose_grid(g,h,ex,cfg,K,beta_grid,delta_combined,tau=1.2,method='component',rule='combined'):
    best=None;diagnostics=[];start=time.perf_counter()
    for beta in beta_grid:
        rec,info=inverse(g,h,ex,cfg,K,float(beta),method=method)
        target=tau*delta_combined
        if rule=='combined':score=((rec['rhoF']-target)/target)**2+((rec['rhoPhi']-target)/target)**2
        elif rule=='data':score=((rec['data_residual']-target)/target)**2
        else:raise ValueError(rule)
        row={'beta':float(beta),'score':float(score),'rhoF':float(rec['rhoF']),
             'rhoPhi':float(rec['rhoPhi']),'data_residual':rec['data_residual'],**info}
        if not info['converged'] or not np.isfinite(score):
            row['score']=float('inf')
            row['failure_reason']='fixed point did not converge or score was not finite'
        diagnostics.append(row)
        if info['converged'] and np.isfinite(score) and (best is None or score<best['score']):
            best={'beta':float(beta),'score':float(score),'rec':rec,'info':info}
    if best is None:raise RuntimeError('All parameter candidates failed; no parameter was selected')
    best['search_seconds']=time.perf_counter()-start
    return best,diagnostics

def noise_pair(g,h,epsilon,seed,L):
    rng=np.random.Generator(np.random.MT19937(int(seed)))
    gs=[]
    for y in [g,h]:
        w=rng.standard_normal(y.shape);w[[0,-1]]=0
        gs.append(y+epsilon*l2(y,L)*w/l2(w,L))
    return gs[0],gs[1],float(epsilon*max(l2(g,L),l2(h,L))),float(epsilon*np.hypot(l2(g,L),l2(h,L)))

def errors(rec,ex,cfg):
    x=grid(cfg);f=ex.f(x);p=ex.phi(x)
    return {'REL_f':float(l2(rec['f']-f,cfg.L)/l2(f,cfg.L)),
            'REL_phi':float(l2(rec['phi']-p,cfg.L)/l2(p,cfg.L))}

def prior_parameters(delta,ex):
    beta=(delta/ex.E)**(2/3 if ex.p>=4 else 4/(ex.p+2))
    cutoff=max(1,int(np.floor((2*np.pi/np.pi)*(ex.E/delta)**(1/(ex.p+2)))))
    return beta,cutoff

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,time,platform
from pathlib import Path
import numpy as np
from scipy.special import erfcx,gamma
from scipy.integrate import quad
import revision_core as rc

out=rc.BASE/'validation';out.mkdir(exist_ok=True)
checks={}
x=np.logspace(-8,6,200)
y=rc.ml_negative(.5,x);ref=erfcx(x)
checks['ML_half_max_abs_error']=float(np.max(abs(y-ref)))
checks['ML_half_max_relative_error']=float(np.max(abs(y-ref)/ref))
assert checks['ML_half_max_abs_error']<2e-13
rows=[]
for alpha in [.2,.8]:
    for xx in [1e-4,.01,.1,1.,10.,100.,1e4]:
        def integrand(v):
            sa=np.exp(alpha*v)
            return xx*np.sin(np.pi*alpha)/np.pi*sa*np.exp(-np.exp(v))/(sa*sa+2*xx*sa*np.cos(np.pi*alpha)+xx*xx)
        z,e=quad(integrand,-300,6,epsabs=2e-16,epsrel=2e-12,limit=400)
        a=float(rc.ml_negative(alpha,xx));err=abs(a-z)
        rows.append(dict(alpha=alpha,x=xx,OPC=a,independent_integral=z,abs_error=err,quad_error=e))
        assert err<2e-12*max(z,1e-4),(alpha,xx,a,z)
checks['ML_independent_integrals']=rows

cfg=rc.Config();ex=rc.example(1)
xx=rc.grid(cfg);v=np.sin(xx)+.35*np.sin(2*xx)
c=rc.project(v,cfg.L,cfg.Nmodes)
checks['DST_roundtrip_max_error']=float(np.max(abs(rc.synthesize(c,cfg.L,cfg.Nx)-v)))
assert checks['DST_roundtrip_max_error']<2e-14
K=rc.kernels(.8,cfg.Nmodes,cfg.Nt,cache_dir=rc.BASE/'cache')
U,info=rc.forward(ex,cfg,K)
ph=rc.project(ex.phi(xx),cfg.L,cfg.Nmodes);f=rc.project(ex.f(xx),cfg.L,cfg.Nmodes)
res=info['coeff']-K.A*ph[:,None]-K.B*f[:,None]-rc.memory(U,ex,cfg,K)
checks['causal_vs_global_convolution_max_error']=float(np.max(abs(res)))
assert np.max(abs(res))<1e-13
ex0=rc.example(1,rho=0);U0,_=rc.forward(ex0,cfg,K)
g,h=U0[:,40],U0[:,-1]
rec,inf=rc.inverse(g,h,ex0,cfg,K,1e-16)
checks['linear_inverse_small_mu']=rc.errors(rec,ex0,cfg)
assert max(checks['linear_inverse_small_mu'].values())<1e-9
joint,ji=rc.inverse(g,h,ex0,cfg,K,1e-16,method='joint')
checks['joint_inverse_small_mu']=rc.errors(joint,ex0,cfg)
assert max(checks['joint_inverse_small_mu'].values())<1e-9

# Independent-data generation pilot, including actual kernel construction.
fine=rc.replace(cfg,Nx=4001,Nmodes=400,Nt=640)
t=time.perf_counter();KF=rc.kernels(.8,400,640,cache_dir=rc.BASE/'cache')
checks['fine_kernel_seconds']=time.perf_counter()-t
UF,fi=rc.forward(ex,fine,KF)
checks['fine_forward_seconds']=fi['seconds']
gf,hf=UF[::4,320],UF[::4,-1]
gn,hn,da,dc=rc.noise_pair(gf,hf,.005,20261203,cfg.L)
t=time.perf_counter();best,diag=rc.choose_grid(gn,hn,ex,cfg,K,np.logspace(-8,-2,61),dc)
checks['pilot_61_grid_search_seconds']=time.perf_counter()-t
checks['pilot_best_beta']=best['beta'];checks['pilot_error']=rc.errors(best['rec'],ex,cfg)
checks['pilot_all_candidates_converged']=all(z['converged'] for z in diag)
checks['environment']={'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()}
checks['status']='passed'
(out/'core_validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in checks.items() if k!='ML_independent_integrals'},indent=2),flush=True)

"""Measure the forward-discretization scale in the certified-rho rate tests."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
import revision_core as rc
import run_revision as run

rows=[];cfg=rc.Config();ex=rc.example(1,rho=1e-4)
for alpha in [.2,.8]:
    fine=rc.replace(cfg,Nx=4001,Nmodes=400,Nt=640)
    superfine=rc.replace(cfg,Nx=8001,Nmodes=800,Nt=1280)
    U,_=rc.forward(ex,fine,run.getK(alpha,fine))
    V,_=rc.forward(ex,superfine,run.getK(alpha,superfine))
    for obs,idx in [('g',.5),('h',1.)]:
        u=U[::4,int(idx*640)];v=V[::8,int(idx*1280)]
        absolute=float(rc.l2(u-v,cfg.L));relative=float(absolute/rc.l2(v,cfg.L))
        rows.append({'alpha':alpha,'rho':ex.rho,'observation':obs,'fine_modes':400,'fine_Nt':640,'fine_Nx':4001,
                     'superfine_modes':800,'superfine_Nt':1280,'superfine_Nx':8001,
                     'absolute_difference':absolute,'relative_difference':relative,
                     'interpretation':'refinement difference, not a rigorous discretization-error upper bound'})
pd.DataFrame(rows).to_csv(run.OUT/'rate_resolution_checks.csv',index=False)
print(pd.DataFrame(rows)[['alpha','observation','absolute_difference','relative_difference']].to_string(index=False),flush=True)

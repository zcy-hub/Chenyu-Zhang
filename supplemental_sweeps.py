"""Paired-noise sensitivity and residual/spectral diagnostics for revision.

Run after validate_core.py. All settings and seeds are specified before
looking at errors; no exact reconstruction is used to choose a parameter.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
from dataclasses import replace, asdict
import csv, json, time, platform
import numpy as np
from revision_core import (Config, example, kernels, grid, forward, inverse,
    choose_grid, project, synthesize, memory, kappas, noise_pair, errors,
    prior_parameters, l2)

BASE=Path(__file__).resolve().parent
OUT=BASE/'supplemental_results'
OUT.mkdir(exist_ok=True)
CACHE=BASE/'kernel_cache'
REPS=20
EPSILON=.005

def save_csv(name,rows):
    if not rows:return
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def observations(ex,cfg,alpha):
    fine=replace(cfg,Nx=4001,Nmodes=400,Nt=640)
    K=kernels(alpha,fine.Nmodes,fine.Nt,fine.L,fine.T,fine.r,CACHE)
    U,info=forward(ex,fine,K)
    ix=int(round(fine.Nt*fine.t0/fine.T))
    # Nested evaluation grids: no extra interpolation or reprojection of data.
    return U[::4,ix],U[::4,-1],{k:v for k,v in info.items() if k!='coeff'}

def summarize(rows,keys):
    groups={}
    for row in rows:groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    result=[]
    for key,vals in groups.items():
        r=dict(zip(keys,key));r['n']=len(vals)
        for col in ['REL_f','REL_phi','beta','iter','seconds']:
            a=np.array([q[col] for q in vals]);r[col+'_mean']=float(a.mean())
            r[col+'_sd']=float(a.std(ddof=1))
        r['failures']=sum(not q['converged'] for q in vals)
        result.append(r)
    return result

def run_sweeps():
    cfg=Config();raw=[];starts=time.perf_counter()
    settings=[]
    for alpha in [.2,.8]:
        for strength in [0.,1e-4,.01,.1,.5,1.,2.]:
            ex=example(1,strength)
            g,h,fi=observations(ex,cfg,alpha)
            K=kernels(alpha,cfg.Nmodes,cfg.Nt,cfg.L,cfg.T,cfg.r,CACHE)
            for rep in range(REPS):
                seed=20261203+int(alpha*100)*10000+rep
                gd,hd,delta,combined=noise_pair(g,h,EPSILON,seed,cfg.L)
                beta,_=prior_parameters(delta,ex)
                for method in ['component','linear']:
                    rec,info=inverse(gd,hd,ex,cfg,K,beta,method=method)
                    raw.append({'study':'rho','alpha':alpha,'rho':strength,'t0':cfg.t0,
                        'epsilon':EPSILON,'rep':rep,'seed':seed,'method':method,
                        'delta':delta,'beta':beta,**errors(rec,ex,cfg),**info})
            settings.append({'study':'rho','alpha':alpha,'rho':strength,'forward':fi})
            save_csv('sweep_raw.csv',raw)
            print(f'rho alpha={alpha} rho={strength:g} done',flush=True)
        for ratio in [.1,.25,.5,.75,.9]:
            c=replace(cfg,t0=ratio);ex=example(1,.01)
            g,h,fi=observations(ex,c,alpha)
            K=kernels(alpha,c.Nmodes,c.Nt,c.L,c.T,c.r,CACHE)
            for rep in range(REPS):
                seed=20261203+int(alpha*100)*10000+rep
                gd,hd,delta,combined=noise_pair(g,h,EPSILON,seed,c.L)
                beta,_=prior_parameters(delta,ex)
                rec,info=inverse(gd,hd,ex,c,K,beta)
                raw.append({'study':'time_ratio','alpha':alpha,'rho':ex.rho,'t0':ratio,
                    'epsilon':EPSILON,'rep':rep,'seed':seed,'method':'component',
                    'delta':delta,'beta':beta,**errors(rec,ex,c),**info})
            settings.append({'study':'time_ratio','alpha':alpha,'t0':ratio,'forward':fi})
            save_csv('sweep_raw.csv',raw)
            print(f'time ratio alpha={alpha} t0={ratio:g} done',flush=True)
    save_csv('sweep_summary.csv',summarize(raw,['study','alpha','rho','t0','method']))
    (OUT/'sweep_metadata.json').write_text(json.dumps({'configuration':asdict(cfg),
        'fine_grid':{'Nx':4001,'Nmodes':400,'Nt':640},'repetitions':REPS,
        'seed_formula':'20261203 + int(alpha*100)*10000 + rep',
        'parameter_rule':'beta=(delta/E)^(2/3), E from exact finite-sine p=4 norm',
        'paired_directions':True,'settings':settings,'seconds':time.perf_counter()-starts,
        'python':platform.python_version()},indent=2),encoding='utf-8')

def run_diagnostics():
    cfg=Config();ex=example(1,.01);spec=[];resid=[];settings=[]
    for alpha in [.2,.8]:
        K=kernels(alpha,cfg.Nmodes,cfg.Nt,cfg.L,cfg.T,cfg.r,CACHE)
        kap=kappas(K,cfg.t0)
        for i,n in enumerate(range(1,cfg.Nmodes+1)):
            spec.append({'alpha':alpha,'n':n,'lambda':K.lam[i],
                **{f'abs_a{j+1}':float(1/abs(kap[j,i])) for j in range(4)}})
        g,h,fi=observations(ex,cfg,alpha)
        seed=20261203+int(alpha*100)*10000
        gd,hd,delta,combined=noise_pair(g,h,EPSILON,seed,cfg.L)
        best,diag=choose_grid(gd,hd,ex,cfg,K,np.logspace(-10,-2,81),combined)
        state=best['rec']['U'];N=memory(state,ex,cfg,K)
        gt=project(gd,cfg.L,cfg.Nmodes)-N[:,cfg.Nt//2]
        ht=project(hd,cfg.L,cfg.Nmodes)-N[:,-1]
        for d in diag:
            beta=d['beta']
            fixed_f=float(np.linalg.norm(beta/(kap[0]**2+beta)*ht)+
                          np.linalg.norm(beta/(kap[1]**2+beta)*gt))
            fixed_phi=float(np.linalg.norm(beta/(kap[2]**2+beta)*ht)+
                            np.linalg.norm(beta/(kap[3]**2+beta)*gt))
            resid.append({'alpha':alpha,'seed':seed,'epsilon':EPSILON,
                'selected_beta':best['beta'],'target':1.2*combined,
                'fixed_f':fixed_f,'fixed_phi':fixed_phi,**d})
        settings.append({'alpha':alpha,'selected_beta':best['beta'],
            'delta':delta,'combined':combined,'score':best['score'],
            'selected_errors':errors(best['rec'],ex,cfg),
            'failed_candidates':sum(not d['converged'] for d in diag)})
        print(f'diagnostics alpha={alpha} done',flush=True)
    save_csv('spectral_coefficients.csv',spec);save_csv('residual_curves.csv',resid)
    (OUT/'diagnostic_metadata.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')

if __name__=='__main__':
    run_sweeps();run_diagnostics()

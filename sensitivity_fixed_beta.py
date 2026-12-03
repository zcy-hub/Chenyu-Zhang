"""Sensitivity with a fixed, data-selected baseline parameter.

A separate pilot noise seed at rho=.01,t0=.5,epsilon=.001 selects beta
without exact unknowns. That beta is then held fixed across each sweep;
20 other paired noise directions quantify variability, conditional on beta.
The conservative a-priori sweep remains available in supplemental_sweeps.py.
"""
from supplemental_sweeps import *

def run():
    cfg=Config();rows=[];pilots=[];epsilon=.001
    for alpha in [.2,.8]:
        ex=example(1,.01)
        g,h,fi=observations(ex,cfg,alpha)
        K=kernels(alpha,cfg.Nmodes,cfg.Nt,cfg.L,cfg.T,cfg.r,CACHE)
        pilot_seed=20261203+int(alpha*100)*10000+9999
        gd,hd,delta,combined=noise_pair(g,h,epsilon,pilot_seed,cfg.L)
        best,diag=choose_grid(gd,hd,ex,cfg,K,np.logspace(-12,-2,101),combined)
        beta=best['beta']
        pilots.append({'alpha':alpha,'seed':pilot_seed,'epsilon':epsilon,
            'rho':ex.rho,'t0':cfg.t0,'beta':beta,'score':best['score'],
            'rule':'original combined-equation heuristic, tau=1.2',
            'grid':'10^(-12+.1*j), j=0..100'})
        for strength in [0.,1e-4,.01,.1,.5,1.,2.]:
            ex=example(1,strength);g,h,fi=observations(ex,cfg,alpha)
            for rep in range(REPS):
                seed=20261203+int(alpha*100)*10000+rep
                gd,hd,delta,combined=noise_pair(g,h,epsilon,seed,cfg.L)
                for method in ['component','linear']:
                    rec,info=inverse(gd,hd,ex,cfg,K,beta,method=method)
                    rows.append({'study':'rho','alpha':alpha,'rho':strength,'t0':cfg.t0,
                        'epsilon':epsilon,'rep':rep,'seed':seed,'method':method,
                        'delta':delta,'beta':beta,**errors(rec,ex,cfg),**info})
            save_csv('sensitivity_raw.csv',rows)
        for ratio in [.1,.25,.5,.75,.9]:
            c=replace(cfg,t0=ratio);ex=example(1,.01)
            g,h,fi=observations(ex,c,alpha)
            for rep in range(REPS):
                seed=20261203+int(alpha*100)*10000+rep
                gd,hd,delta,combined=noise_pair(g,h,epsilon,seed,c.L)
                rec,info=inverse(gd,hd,ex,c,K,beta)
                rows.append({'study':'time_ratio','alpha':alpha,'rho':ex.rho,'t0':ratio,
                    'epsilon':epsilon,'rep':rep,'seed':seed,'method':'component',
                    'delta':delta,'beta':beta,**errors(rec,ex,c),**info})
            save_csv('sensitivity_raw.csv',rows)
        print(f'fixed-pilot sweep alpha={alpha} beta={beta:g} done',flush=True)
    save_csv('sensitivity_summary.csv',summarize(rows,['study','alpha','rho','t0','method']))
    (OUT/'sensitivity_metadata.json').write_text(json.dumps({'pilot':pilots,
        'fine_grid':{'Nx':4001,'Nmodes':400,'Nt':640},'inverse_grid':asdict(cfg),
        'repetitions':REPS,'paired_directions':True,
        'interpretation':'conditional variability at a pilot-selected fixed beta; no error oracle'},indent=2),encoding='utf-8')

if __name__=='__main__':run()

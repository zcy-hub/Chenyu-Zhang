"""Exploratory low-noise addendum after the broad a-priori pilot.

The broad 1e-2..1e-6 results are retained separately. This addendum is
explicitly exploratory and does not replace or hide that finite-noise range.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import revision_core as rc
import run_revision as run

cfg=rc.Config();ex=rc.example(1,rho=1e-4);levels=np.logspace(-6,-11,6);rows=[]
for alpha in [.2,.8]:
    K=run.getK(alpha,cfg);g,h,_=run.observations(alpha,ex,cfg)
    for ie,eps in enumerate(levels):
        for rep in range(20):
            seed=20261203+950000000+int(alpha*100)*1000000+ie*1000+rep
            gn,hn,da,dc=rc.noise_pair(g,h,eps,seed,cfg.L)
            beta,_=rc.prior_parameters(da,ex);rec,info=rc.inverse(gn,hn,ex,cfg,K,beta)
            rows.append({'alpha':alpha,'rho':ex.rho,'epsilon':eps,'replicate':rep+1,'seed':seed,
                         'delta_absolute':da,'p':ex.p,'E':ex.E,'beta':beta,
                         **rc.errors(rec,ex,cfg),**info,'data_residual':rec['data_residual']})
raw=pd.DataFrame(rows);raw.to_csv(run.OUT/'rate_asymptotic_raw.csv',index=False)
summary=run.summarize(raw,run.OUT/'rate_asymptotic_summary.csv',['alpha','epsilon'])
slopes=[];fig,axes=plt.subplots(1,2,figsize=(8,3.2))
for ax,var in zip(axes,['f','phi']):
    for alpha in [.2,.8]:
        s=summary[summary.alpha==alpha].sort_values('epsilon')
        slope=float(np.polyfit(np.log(s.epsilon),np.log(s['REL_'+var+'_mean']),1)[0])
        slopes.append({'alpha':alpha,'component':var,'six_level_slope':slope,'epsilon_min':float(levels.min()),'epsilon_max':float(levels.max())})
        ax.errorbar(s.epsilon,s['REL_'+var+'_mean'],yerr=s['REL_'+var+'_sd'],fmt='o-',capsize=2,label=f'alpha={alpha:g}; slope={slope:.3f}')
    s=summary[summary.alpha==.8].sort_values('epsilon');xx=np.array([levels.min(),levels.max()])
    yy=float(s['REL_'+var+'_mean'].iloc[-1]);ax.plot(xx,yy*(xx/levels.max())**(2/3),'k--',label='Reference slope 2/3')
    ax.set(xscale='log',yscale='log',xlabel='Relative noise amplitude',ylabel='Relative '+var+' error');ax.legend(fontsize=8)
fig.suptitle('Exploratory low-noise diagnostic: prescribed a priori parameters, rho=1e-4')
fig.tight_layout();run.savefig(fig,'apriori_low_noise_diagnostic')
pd.DataFrame(slopes).to_csv(run.OUT/'rate_asymptotic_slopes.csv',index=False)
(run.OUT/'rate_asymptotic_protocol.json').write_text(json.dumps({'status':'exploratory addendum after broad pilot',
    'broad_original_results':'rate_raw.csv','relative_noise_levels':levels.tolist(),'repetitions':20,'rho':1e-4,
    'parameters':'mu=eta=(delta_absolute/E)^(2/3); p=4; exact finite-sine source bound E',
    'interpretation':'finite-grid observed slopes are not a proof of a continuous convergence rate'},indent=2),encoding='utf-8')
print(pd.DataFrame(slopes).to_string(index=False),flush=True)

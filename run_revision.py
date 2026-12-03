"""Run the independent-discretization revision experiments (no oracle tuning)."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
import argparse,json,time,platform,sys
import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import gamma
import revision_core as rc

ROOT=rc.BASE
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
CACHE=ROOT/'cache'
EPS=np.array([1e-2,5e-3,1e-3,1e-4,1e-5,1e-6])
BETAS=np.logspace(-12,-2,101)
REPS=20
SEED=20261203
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                     'font.size':10,'axes.grid':True,'grid.alpha':.2,'savefig.dpi':220})

def log(s):print(s,flush=True)
def getK(alpha,cfg):return rc.kernels(alpha,cfg.Nmodes,cfg.Nt,cfg.L,cfg.T,cfg.r,CACHE)
def observations(alpha,ex,cfg,fine_nt=640):
    fine=rc.replace(cfg,Nx=4001,Nmodes=400,Nt=fine_nt)
    U,info=rc.forward(ex,fine,getK(alpha,fine))
    i0=int(round(cfg.t0/cfg.T*fine_nt))
    return U[::4,i0],U[::4,-1],info['seconds']

def summarize(raw,path,groups):
    rows=[]
    for key,g in raw.groupby(groups,sort=False):
        if not isinstance(key,tuple):key=(key,)
        row=dict(zip(groups,key))
        row['realizations']=len(g)
        for name in ['REL_f','REL_phi','beta','data_residual','iter','seconds']:
            if name not in g:continue
            vals=g[name].to_numpy()
            row[name+'_mean']=float(np.mean(vals));row[name+'_sd']=float(np.std(vals,ddof=1))
        if 'beta' in g:
            row['beta_median']=float(g.beta.median());row['beta_q25']=float(g.beta.quantile(.25));row['beta_q75']=float(g.beta.quantile(.75))
            row['beta_min']=float(g.beta.min());row['beta_max']=float(g.beta.max())
            row['grid_boundary_count']=int(np.sum((g.beta==BETAS[0])|(g.beta==BETAS[-1])))
        row['all_converged']=bool(g.converged.all())
        rows.append(row)
    frame=pd.DataFrame(rows);frame.to_csv(path,index=False)
    return frame

def savefig(fig,name):
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

def plot_reconstructions():
    for path in sorted(OUT.glob('main_a*_ex*_arrays.npz')):
        q=np.load(path);name=path.name.replace('_arrays.npz','');x=q['x'];meta=q['metadata']
        fig,axes=plt.subplots(1,2,figsize=(8,3.2))
        for ax,var,label in zip(axes,['f','phi'],['Source f(x)','Initial value phi(x)']):
            ax.plot(x,q['exact_'+var],'k-',lw=1.2,label='Exact')
            for epsilon,color in zip(EPS[:3],['#159447','#1f58ae','#bd333b']):
                select=np.isclose(meta[:,0],epsilon,rtol=1e-10,atol=0)
                vals=q['reconstructed_'+var][select,0,:]
                mean=vals.mean(axis=0);sd=vals.std(axis=0,ddof=1)
                ax.plot(x,mean,color=color,lw=1,label=f'epsilon={epsilon:g}')
                ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.12,linewidth=0)
            ax.set(xlabel='x',ylabel=label,xlim=(0,2*np.pi));ax.grid(False)
        axes[0].legend(fontsize=7)
        fig.suptitle(name.replace('main_','').replace('_','; ')+': mean and one sample SD, 20 realizations')
        fig.tight_layout();savefig(fig,'reconstruction_'+name.replace('main_',''))

def run_main():
    cfg=rc.Config();allrows=[];diagrows=[]
    for alpha in [.2,.8]:
      K=getK(alpha,cfg)
      for j in [1,2,3]:
        ex=rc.example(j);case=f'main_a{alpha:g}_ex{j}';path=OUT/(case+'_raw.csv')
        if path.exists():
            allrows.extend(pd.read_csv(path).to_dict('records'));log('resume '+case);continue
        started=time.perf_counter();g,h,fs=observations(alpha,ex,cfg)
        gr,hr,fs2=observations(alpha,ex,cfg,1280)
        refinement={'alpha':alpha,'example':j,'rho':ex.rho,'fine_modes':400,'fine_Nx':4001,
                    'fine_Nt':640,'refinement_Nt':1280,'g_relative_difference':float(rc.l2(g-gr,cfg.L)/rc.l2(gr,cfg.L)),
                    'h_relative_difference':float(rc.l2(h-hr,cfg.L)/rc.l2(hr,cfg.L)),
                    'forward_seconds':fs,'refinement_seconds':fs2}
        (OUT/(case+'_refinement.json')).write_text(json.dumps(refinement,indent=2),encoding='utf-8')
        caserows=[];arrayg=[];arrayh=[];arrayf=[];arrayp=[];arraymeta=[]
        for ie,eps in enumerate(EPS):
          for rep in range(REPS):
            seed=SEED+int(alpha*100)*1000000+j*100000+ie*1000+rep
            gn,hn,da,dc=rc.noise_pair(g,h,eps,seed,cfg.L)
            best,diag=rc.choose_grid(gn,hn,ex,cfg,K,BETAS,dc)
            common=dict(alpha=alpha,example=j,rho=ex.rho,epsilon=eps,replicate=rep+1,seed=seed,
                        delta_absolute=da,delta_combined=dc,p=ex.p,E=ex.E)
            rec=best['rec'];info=best['info'];beta=best['beta']
            row={**common,'method':'component','parameter_rule':'combined_residual_grid','beta':beta,
                 **rc.errors(rec,ex,cfg),**info,'seconds':best['search_seconds'],
                 'rhoF':rec['rhoF'],'rhoPhi':rec['rhoPhi'],'data_residual':rec['data_residual']}
            caserows.append(row)
            for z in diag if rep==0 else []:diagrows.append({**common,**z})
            fstack=[rec['f']];pstack=[rec['phi']]
            lin,li=rc.inverse(gn,hn,ex,cfg,K,beta,method='linear')
            caserows.append({**common,'method':'ignore_nonlinearity','parameter_rule':'same_beta_as_component',
                             'beta':beta,**rc.errors(lin,ex,cfg),**li,'data_residual':lin['data_residual']})
            fstack.append(lin['f']);pstack.append(lin['phi'])
            _,cut=rc.prior_parameters(da,ex);cut=min(cut,cfg.Nmodes)
            tr,ti=rc.inverse(gn,hn,ex,cfg,K,0.,method='cutoff',cutoff=cut)
            caserows.append({**common,'method':'spectral_cutoff','parameter_rule':'prespecified_source_bound_cutoff',
                             'beta':np.nan,'cutoff':cut,**rc.errors(tr,ex,cfg),**ti,'data_residual':tr['data_residual']})
            fstack.append(tr['f']);pstack.append(tr['phi'])
            arrayg.append(gn);arrayh.append(hn);arrayf.append(fstack);arrayp.append(pstack);arraymeta.append([eps,rep+1,seed])
          pd.DataFrame(caserows).to_csv(OUT/(case+'_checkpoint.csv'),index=False)
          log(f'{case}: epsilon={eps:g}, {REPS} paired realizations complete; elapsed {time.perf_counter()-started:.1f}s')
        pd.DataFrame(caserows).to_csv(path,index=False)
        np.savez_compressed(OUT/(case+'_arrays.npz'),x=rc.grid(cfg),exact_f=ex.f(rc.grid(cfg)),exact_phi=ex.phi(rc.grid(cfg)),
                            exact_g=g,exact_h=h,noisy_g=np.array(arrayg),noisy_h=np.array(arrayh),
                            reconstructed_f=np.array(arrayf),reconstructed_phi=np.array(arrayp),
                            metadata=np.array(arraymeta),methods=np.array(['component','ignore_nonlinearity','spectral_cutoff']))
        allrows.extend(caserows)
        raw=pd.DataFrame(allrows);raw.to_csv(OUT/'main_all_raw.csv',index=False)
        summarize(raw,OUT/'main_summary.csv',['alpha','example','epsilon','method','parameter_rule'])
    raw=pd.DataFrame(allrows);raw.to_csv(OUT/'main_all_raw.csv',index=False)
    if diagrows:pd.DataFrame(diagrows).to_csv(OUT/'main_first_realization_grid_curves.csv',index=False)
    summary=summarize(raw,OUT/'main_summary.csv',['alpha','example','epsilon','method','parameter_rule'])
    for alpha in [.2,.8]:
      for j in [1,2,3]:
        s=summary[(summary.alpha==alpha)&(summary.example==j)]
        fig,axes=plt.subplots(1,2,figsize=(8,3.2))
        for ax,variable in zip(axes,['f','phi']):
          for method,label in [('component','Componentwise'),('ignore_nonlinearity','Ignore nonlinearity'),('spectral_cutoff','Spectral cutoff')]:
            q=s[s.method==method].sort_values('epsilon')
            ax.errorbar(q.epsilon,q['REL_'+variable+'_mean'],yerr=q['REL_'+variable+'_sd'],fmt='o-',capsize=2,label=label)
          ax.set(xscale='log',yscale='log',xlabel='Relative noise amplitude',ylabel='Relative '+variable+' error')
        axes[0].legend(fontsize=8);fig.suptitle(f'Example {j}, alpha={alpha:g}: independent-data tests, 20 realizations')
        fig.tight_layout();savefig(fig,f'main_a{alpha:g}_ex{j}')
    plot_reconstructions()
    log('MAIN COMPLETE')

def run_rate():
    cfg=rc.Config();rows=[];curves=[];ex=rc.example(1,rho=1e-4)
    for alpha in [.2,.8]:
      K=getK(alpha,cfg);g,h,_=observations(alpha,ex,cfg)
      for ie,eps in enumerate(EPS):
       for rep in range(REPS):
        seed=SEED+900000000+int(alpha*100)*1000000+ie*1000+rep
        gn,hn,da,dc=rc.noise_pair(g,h,eps,seed,cfg.L);beta,_=rc.prior_parameters(da,ex)
        rec,info=rc.inverse(gn,hn,ex,cfg,K,beta)
        rows.append(dict(alpha=alpha,example=1,rho=ex.rho,p=4,E=ex.E,epsilon=eps,replicate=rep+1,seed=seed,
                         delta_absolute=da,beta=beta,**rc.errors(rec,ex,cfg),**info,data_residual=rec['data_residual']))
        curves.append([alpha,eps,rep+1,*rec['fcoef'],*rec['phicoef']])
      log(f'rate alpha={alpha:g}: complete')
    raw=pd.DataFrame(rows);raw.to_csv(OUT/'rate_raw.csv',index=False)
    summary=summarize(raw,OUT/'rate_summary.csv',['alpha','epsilon'])
    pd.DataFrame(curves).to_csv(OUT/'rate_raw_coefficients.csv',index=False)
    slopes=[];fig,axes=plt.subplots(1,2,figsize=(8,3.2))
    for ax,var in zip(axes,['f','phi']):
      for alpha in [.2,.8]:
        q=summary[summary.alpha==alpha].sort_values('epsilon')
        slope=float(np.polyfit(np.log(q.epsilon),np.log(q['REL_'+var+'_mean']),1)[0])
        slopes.append({'alpha':alpha,'component':var,'all_six_noise_levels_slope':slope})
        ax.errorbar(q.epsilon,q['REL_'+var+'_mean'],yerr=q['REL_'+var+'_sd'],fmt='o-',capsize=2,label=f'alpha={alpha:g}, slope={slope:.3f}')
      anchor=summary[(summary.alpha==.8)].sort_values('epsilon')
      yr=float(anchor['REL_'+var+'_mean'].iloc[-1]);xr=float(anchor.epsilon.iloc[-1])
      xs=np.array([1e-6,1e-2]);ax.plot(xs,yr*(xs/xr)**(2/3),'k--',label='Reference slope 2/3')
      ax.set(xscale='log',yscale='log',xlabel='Relative noise amplitude',ylabel='Relative '+var+' error');ax.legend(fontsize=8)
    fig.suptitle('Example 1, rho=1e-4: prescribed a priori parameters; 20 realizations')
    fig.tight_layout();savefig(fig,'apriori_rate_ex1')
    pd.DataFrame(slopes).to_csv(OUT/'rate_observed_slopes.csv',index=False)
    log('RATE COMPLETE')

def run_comparison():
    cfg=rc.Config();rows=[];ex=rc.example(1)
    for alpha in [.2,.8]:
      K=getK(alpha,cfg);g,h,_=observations(alpha,ex,cfg)
      for ie,eps in enumerate(EPS[:3]):
       for rep in range(REPS):
        seed=SEED+int(alpha*100)*1000000+100000+ie*1000+rep
        gn,hn,da,dc=rc.noise_pair(g,h,eps,seed,cfg.L)
        for method in ['component','joint']:
          best,diag=rc.choose_grid(gn,hn,ex,cfg,K,BETAS,dc,method=method,rule='data')
          rec=best['rec'];info=best['info']
          rows.append({'alpha':alpha,'example':1,'rho':ex.rho,'epsilon':eps,'replicate':rep+1,'seed':seed,'method':method,
                       'beta':best['beta'],**rc.errors(rec,ex,cfg),**info,'seconds':best['search_seconds'],
                       'data_residual':rec['data_residual'],'target':1.2*dc})
       pd.DataFrame(rows).to_csv(OUT/'joint_comparison_checkpoint.csv',index=False)
       log(f'joint comparison alpha={alpha:g}, epsilon={eps:g}: complete')
    raw=pd.DataFrame(rows);raw.to_csv(OUT/'joint_comparison_raw.csv',index=False)
    summary=summarize(raw,OUT/'joint_comparison_summary.csv',['alpha','epsilon','method'])
    fig,axes=plt.subplots(1,2,figsize=(8,3.2))
    for ax,var in zip(axes,['f','phi']):
      for alpha in [.2,.8]:
       for method,ls in [('component','-'),('joint','--')]:
        q=summary[(summary.alpha==alpha)&(summary.method==method)].sort_values('epsilon')
        ax.errorbar(q.epsilon,q['REL_'+var+'_mean'],yerr=q['REL_'+var+'_sd'],fmt='o'+ls,capsize=2,label=f'{method}, alpha={alpha:g}')
      ax.set(xscale='log',yscale='log',xlabel='Relative noise amplitude',ylabel='Relative '+var+' error');ax.legend(fontsize=7)
    fig.suptitle('Same full-data discrepancy rule: componentwise vs joint 2x2 Tikhonov')
    fig.tight_layout();savefig(fig,'joint_vs_component')
    log('JOINT COMPARISON COMPLETE')

def run_mms():
    rows=[]
    for alpha in [.2,.8]:
      previous=None
      for Nt in [40,80,160,320,640]:
        cfg=rc.Config(Nt=Nt);K=getK(alpha,cfg);ex=rc.example(1)
        x=rc.grid(cfg);shape=np.sin(np.pi*x/cfg.L);t=K.t
        exact=shape[:,None]*(1+t*t)[None,:]
        # Manufactured known forcing q = D^alpha u - u_xx+r^2 u-F(u).
        force_base=shape[:,None]*(gamma(3)/gamma(3-alpha)*t**(2-alpha)+(cfg.r**2+(np.pi/cfg.L)**2)*(1+t*t))[None,:]
        Q=rc.project(force_base,cfg.L,cfg.Nmodes)-rc.nonlinear_coeff(exact,ex,cfg,K)
        ph=rc.project(shape,cfg.L,cfg.Nmodes);C=np.zeros((cfg.Nmodes,Nt+1));F=np.zeros_like(C)
        C[:,0]=ph;U=np.zeros_like(exact);U[:,0]=rc.synthesize(ph,cfg.L,cfg.Nx)
        F[:,0]=rc.nonlinear_coeff(U[:,0],ex,cfg,K)
        tic=time.perf_counter()
        for m in range(1,Nt+1):
          N=np.sum(K.W[:,:m]*(F[:,m-1::-1]+Q[:,m-1::-1]),axis=1)
          C[:,m]=K.A[:,m]*ph+N;U[:,m]=rc.synthesize(C[:,m],cfg.L,cfg.Nx)
          F[:,m]=rc.nonlinear_coeff(U[:,m],ex,cfg,K)
        final=float(rc.l2(U[:,-1]-exact[:,-1],cfg.L));maximum=float(np.max(rc.l2(U-exact,cfg.L)))
        row=dict(alpha=alpha,rho=ex.rho,Nt=Nt,Nx=cfg.Nx,modes=cfg.Nmodes,final_L2_error=final,
                 maximum_time_L2_error=maximum,observed_final_order=np.nan if previous is None else np.log2(previous/final),
                 seconds=time.perf_counter()-tic)
        rows.append(row);previous=final;log('MMS '+json.dumps(row))
    pd.DataFrame(rows).to_csv(OUT/'mms_forward_convergence.csv',index=False)
    fig,ax=plt.subplots(figsize=(4.5,3.4))
    for a in [.2,.8]:
      q=pd.DataFrame(rows);q=q[q.alpha==a];ax.loglog(1/q.Nt,q.final_L2_error,'o-',label=f'alpha={a:g}')
    xx=np.array([1/640,1/40]);ax.loglog(xx,.1*xx,'k--',label='Reference slope 1')
    ax.set(xlabel='Time step',ylabel='Final-time L2 error',title='Manufactured nonlinear forward solution');ax.legend(fontsize=8)
    fig.tight_layout();savefig(fig,'mms_forward_convergence')
    log('MMS COMPLETE')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['main','rate','comparison','mms','all'],default='all');args=parser.parse_args()
    manifest={'date':'2026-12-03','base_seed':SEED,'rng':'NumPy MT19937 (not MATLAB-compatible draws)',
              'relative_noise_amplitudes':EPS.tolist(),'repetitions':REPS,'beta_grid':BETAS.tolist(),
              'coarse_config':rc.Config().__dict__,'fine_grid':{'Nx':4001,'Nmodes':400,'Nt':640},
              'fine_refinement_Nt':1280,'rate_rho':1e-4,'ML':'Garrappa OPC negative-real specialization; no fallback',
              'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}
    (OUT/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for stage,func in [('mms',run_mms),('rate',run_rate),('main',run_main),('comparison',run_comparison)]:
        if args.stage in [stage,'all']:func()

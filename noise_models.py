"""Matched-norm alternative-noise experiments, Reviewer 1 comment 3.3.

The parameter selector is the same combined-equation residual heuristic as
run_revision.py. Exact reconstruction errors are evaluated only after beta
has been chosen; they never enter the search objective.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
import argparse,hashlib,json,platform,time
import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import revision_core as rc

BASE=Path(__file__).resolve().parent
OUT=BASE/'noise_results'
BETAS=np.logspace(-12,-2,101)
EPSILON=.005
TAU=1.2
BASE_SEED=202612033300
MODELS=('gaussian','uniform','correlated')
LABELS={'gaussian':'Gaussian directions','uniform':'Uniform directions',
        'correlated':'Smooth correlated directions'}

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def log(message):print(message,flush=True)
def pl_l2(y,L):
    """Exact continuous L2 norm of the piecewise-linear grid interpolant."""
    y=np.asarray(y);h=L/(len(y)-1)
    return float(np.sqrt(h/3*np.sum(y[:-1]**2+y[:-1]*y[1:]+y[1:]**2)))

def direction(rng,model,cfg):
    if model=='gaussian':w=rng.standard_normal(cfg.Nx)
    elif model=='uniform':w=rng.uniform(-1,1,cfg.Nx)
    elif model=='correlated':
        n=np.arange(1,cfg.Nx-1,dtype=float)
        coefficients=rng.standard_normal(cfg.Nx-2)*np.exp(-(n/15.)**2)
        w=rc.synthesize(coefficients,cfg.L,cfg.Nx)
    else:raise ValueError(model)
    w[[0,-1]]=0.
    norm=float(rc.l2(w,cfg.L))
    if not np.isfinite(norm) or norm<=0:raise FloatingPointError('Invalid noise direction')
    return w/norm

def add_noise_pair(g,h,model,seed,cfg):
    rng=np.random.Generator(np.random.MT19937(int(seed)))
    noisy=[];checks={}
    for name,y in [('g',g),('h',h)]:
        unit=direction(rng,model,cfg)
        target=float(EPSILON*rc.l2(y,cfg.L))
        noise=target*unit
        achieved=float(rc.l2(noise,cfg.L))
        # Parseval verifies an exact continuous L2 norm interpretation: each
        # endpoint-zero grid vector has a unique Dirichlet sine interpolant.
        sine_l2=float(np.linalg.norm(rc.project(noise,cfg.L,cfg.Nx-2)))
        if not np.isclose(achieved,target,rtol=2e-13,atol=1e-16):
            raise AssertionError('Noise normalization failed')
        if not np.isclose(sine_l2,achieved,rtol=2e-13,atol=1e-16):
            raise AssertionError('Sine-interpolant Parseval norm mismatch')
        noisy.append(y+noise)
        checks.update({name+'_target_noise_L2':target,name+'_achieved_noise_L2':achieved,
                       name+'_sine_interpolant_noise_L2':sine_l2,
                       name+'_piecewise_linear_noise_L2':pl_l2(noise,cfg.L)})
    da=max(checks['g_achieved_noise_L2'],checks['h_achieved_noise_L2'])
    dc=float(np.hypot(checks['g_achieved_noise_L2'],checks['h_achieved_noise_L2']))
    return noisy[0],noisy[1],da,dc,checks

def summarize(raw):
    rows=[]
    for (alpha,model),q in raw.groupby(['alpha','noise_model'],sort=True):
        row={'alpha':alpha,'noise_model':model,'epsilon':EPSILON,'realizations':len(q)}
        for key in ['REL_f','REL_phi','beta','iter','search_seconds','data_residual','rhoF','rhoPhi']:
            row[key+'_mean']=float(q[key].mean());row[key+'_sd']=float(q[key].std(ddof=1))
        row.update(beta_median=float(q.beta.median()),beta_q25=float(q.beta.quantile(.25)),
                   beta_q75=float(q.beta.quantile(.75)),beta_min=float(q.beta.min()),
                   beta_max=float(q.beta.max()),all_converged=bool(q.converged.all()),
                   grid_boundary_count=int(np.sum((q.beta==BETAS[0])|(q.beta==BETAS[-1]))),
                   failed_candidate_count=int(q.failed_candidate_count.sum()))
        rows.append(row)
    return pd.DataFrame(rows)

def figures(summary):
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                         'font.size':10,'axes.grid':True,'grid.alpha':.2,'savefig.dpi':220})
    fig,axes=plt.subplots(1,2,figsize=(8,3.2))
    for ax,var in zip(axes,['f','phi']):
        for offset,alpha in [(-.18,.2),(.18,.8)]:
            q=summary[summary.alpha==alpha].set_index('noise_model').loc[list(MODELS)]
            ax.bar(np.arange(3)+offset,q['REL_'+var+'_mean'],width=.34,
                   yerr=q['REL_'+var+'_sd'],capsize=3,label=f'alpha={alpha:g}')
        ax.set_xticks(range(3),['Gaussian','Uniform','Correlated'])
        ax.set_ylabel('Relative '+var+' error');ax.set_yscale('log')
    axes[0].legend(fontsize=8)
    fig.suptitle('Example 1, rho=0.01, relative noise 0.005; 20 realizations')
    fig.tight_layout()
    for suffix in ['png','pdf']:fig.savefig(OUT/('matched_noise_errors.'+suffix),bbox_inches='tight')
    plt.close(fig)

def interpretation(summary):
    lines=['# Alternative-noise experiment','',
           'These are new independent-data experiments, not replacements inferred from the original table entries.',
           'All three noise types use the same combined-equation residual grid criterion as the main revision batch.',
           'No exact-solution reconstruction error is used to select the regularization parameter.','',
           '| alpha | Noise | Relative source error mean +/- SD | Relative initial error mean +/- SD | beta median [min,max] | Boundary selections |',
           '|---|---|---|---|---|---|']
    for _,q in summary.iterrows():
        lines.append(f"| {q.alpha:g} | {q.noise_model} | {q.REL_f_mean:.4g} +/- {q.REL_f_sd:.3g} | {q.REL_phi_mean:.4g} +/- {q.REL_phi_sd:.3g} | {q.beta_median:.3g} [{q.beta_min:.3g},{q.beta_max:.3g}] | {int(q.grid_boundary_count)} |")
    lines+=['','The errors above are measured after the parameter has been selected from the 101-point grid.',
            'The comparisons use prescribed equal L2 amplitudes, not equal entrywise variances.',
            'The trapezoidal norm equals the exact continuous L2 norm of the endpoint-zero Dirichlet sine interpolant through the grid values.',
            'The exact continuous norm of the alternative piecewise-linear interpolant is also recorded as a discretization diagnostic; it is not used for normalization or selection.',
            'The correlated directions are generated from independent normal sine coefficients multiplied by exp(-(n/15)^2), n=1,...,999, before norm normalization.',
            'The observation directions are independent. Normalization makes entries dependent even for the Gaussian and uniform input draws.',
            'This single-example check addresses dependence on noise structure in the tested regime; it does not establish field-data robustness or a nonlinear discrepancy convergence theorem.','']
    for alpha in [.2,.8]:
        q=summary[summary.alpha==alpha].set_index('noise_model')
        for var in ['f','phi']:
            base=q.loc['gaussian','REL_'+var+'_mean']
            lines.append(f"At alpha={alpha:g}, the mean relative {var} error ratios to Gaussian noise are {q.loc['uniform','REL_'+var+'_mean']/base:.3g} for uniform directions and {q.loc['correlated','REL_'+var+'_mean']/base:.3g} for correlated directions.")
    (OUT/'interpretation.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main(repetitions=20,resume=False):
    OUT.mkdir(exist_ok=True)
    cfg=rc.Config();fine=rc.replace(cfg,Nx=4001,Nmodes=400,Nt=640);ex=rc.example(1,rho=.01)
    hashes={'revision_core.py':digest(BASE/'revision_core.py'),'noise_models.py':digest(__file__)}
    metadata={'date':'2026-12-03','example':1,'rho':.01,'alphas':[.2,.8],
              'epsilon':EPSILON,'repetitions_per_model':repetitions,'noise_models':list(MODELS),
              'coarse_config':cfg.__dict__,'fine_config':fine.__dict__,
              'observation_transfer':'Exact nested-grid restriction: every fourth spatial point; t0=T/2 is on both grids.',
              'parameter_rule':'combined_equation_residual_grid','tau':TAU,'beta_grid':BETAS.tolist(),
              'oracle_tuning':False,'base_seed':BASE_SEED,
              'seed_formula':'base_seed + alpha_index*10000 + model_index*1000 + zero_based_replicate',
              'rng':'NumPy MT19937; not MATLAB-compatible draws',
              'gaussian':'Independent N(0,1) grid draws, endpoints zeroed, then prescribed-L2 normalization.',
              'uniform':'Independent Uniform(-1,1) grid draws, endpoints zeroed, then prescribed-L2 normalization.',
              'correlated':'Independent N(0,1) sine coefficients c_n*exp(-(n/15)^2), n=1,...,999, then prescribed-L2 normalization.',
              'observation_noise_independence':'Independent directions for g and h; RNG is advanced between them.',
              'normalization_norm':'Composite-trapezoidal L2; exactly the continuous L2 norm of the endpoint-zero Dirichlet sine interpolant.',
              'piecewise_linear_L2':'Recorded as an additional exact continuous interpolation diagnostic; not used in selection.',
              'target':'tau * hypot(actual_g_noise_norm, actual_h_noise_norm)',
              'ML':'Independently implemented negative-real OPC specialization; no fallback',
              'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
              'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'code_sha256':hashes}
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    allrows=[]
    for ai,alpha in enumerate([.2,.8]):
        K=rc.kernels(alpha,cfg.Nmodes,cfg.Nt,cfg.L,cfg.T,cfg.r,BASE/'cache')
        KF=rc.kernels(alpha,fine.Nmodes,fine.Nt,fine.L,fine.T,fine.r,BASE/'cache')
        UF,finfo=rc.forward(ex,fine,KF)
        i0=int(round(cfg.t0/cfg.T*fine.Nt));g,h=UF[::4,i0],UF[::4,-1]
        del UF
        np.savez_compressed(OUT/f'observations_a{alpha:g}.npz',x=rc.grid(cfg),exact_g=g,exact_h=h,
                            exact_f=ex.f(rc.grid(cfg)),exact_phi=ex.phi(rc.grid(cfg)))
        for mi,model in enumerate(MODELS):
            name=f'a{alpha:g}_{model}';rawpath=OUT/(name+'_raw.csv')
            if resume and rawpath.exists() and (OUT/(name+'_arrays.npz')).exists():
                prior=pd.read_csv(rawpath)
                if len(prior)==repetitions:
                    allrows.extend(prior.to_dict('records'));log('resume '+name);continue
            rows=[];diagnostics=[];ng=[];nh=[];rf=[];rp=[]
            for rep in range(repetitions):
                seed=BASE_SEED+ai*10000+mi*1000+rep
                gn,hn,da,dc,checks=add_noise_pair(g,h,model,seed,cfg)
                best,diag=rc.choose_grid(gn,hn,ex,cfg,K,BETAS,dc,tau=TAU,rule='combined')
                rec,info=best['rec'],best['info']
                common={'alpha':alpha,'example':1,'rho':.01,'noise_model':model,'epsilon':EPSILON,
                        'replicate':rep+1,'seed':seed,'delta_absolute':da,'delta_combined':dc}
                row={**common,'parameter_rule':'combined_equation_residual_grid','beta':best['beta'],
                     'selection_score':best['score'],**rc.errors(rec,ex,cfg),**info,
                     'search_seconds':best['search_seconds'],'rhoF':rec['rhoF'],'rhoPhi':rec['rhoPhi'],
                     'data_residual':rec['data_residual'],'failed_candidate_count':sum(not z['converged'] for z in diag),
                     'forward_seconds':finfo['seconds'],**checks}
                rows.append(row);diagnostics.extend({**common,**d} for d in diag)
                ng.append(gn);nh.append(hn);rf.append(rec['f']);rp.append(rec['phi'])
                pd.DataFrame(rows).to_csv(OUT/(name+'_checkpoint.csv'),index=False)
                if (rep+1)%5==0:log(f'{name}: {rep+1}/{repetitions} complete')
            pd.DataFrame(rows).to_csv(rawpath,index=False)
            pd.DataFrame(diagnostics).to_csv(OUT/(name+'_grid_diagnostics.csv'),index=False)
            np.savez_compressed(OUT/(name+'_arrays.npz'),noisy_g=np.array(ng),noisy_h=np.array(nh),
                                reconstructed_f=np.array(rf),reconstructed_phi=np.array(rp))
            allrows.extend(rows)
            raw=pd.DataFrame(allrows);raw.to_csv(OUT/'noise_raw.csv',index=False)
            summarize(raw).to_csv(OUT/'noise_summary.csv',index=False)
    if hashes['revision_core.py']!=digest(BASE/'revision_core.py'):
        raise RuntimeError('Core source changed during the experiment; do not certify mixed-source results')
    raw=pd.DataFrame(allrows);raw.to_csv(OUT/'noise_raw.csv',index=False)
    summary=summarize(raw);summary.to_csv(OUT/'noise_summary.csv',index=False)
    figures(summary);interpretation(summary)
    checks={'status':'passed','rows':len(raw),'expected_rows':6*repetitions,
            'all_selected_fixed_points_converged':bool(raw.converged.all()),
            'max_relative_noise_norm_deviation':float(max(np.max(abs(raw.g_achieved_noise_L2/raw.g_target_noise_L2-1)),
                                                        np.max(abs(raw.h_achieved_noise_L2/raw.h_target_noise_L2-1)))),
            'max_relative_parseval_deviation':float(max(np.max(abs(raw.g_sine_interpolant_noise_L2/raw.g_achieved_noise_L2-1)),
                                                      np.max(abs(raw.h_sine_interpolant_noise_L2/raw.h_achieved_noise_L2-1)))),
            'failed_candidate_count':int(raw.failed_candidate_count.sum()),'boundary_selection_count':int(summary.grid_boundary_count.sum())}
    if len(raw)!=6*repetitions or not raw.converged.all():raise AssertionError(checks)
    (OUT/'completion_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    log(json.dumps(checks));log('NOISE MODELS COMPLETE')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--repetitions',type=int,default=20)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    main(args.repetitions,args.resume)

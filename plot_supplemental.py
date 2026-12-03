"""Generate figures from saved sensitivity, residual and spectrum runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from revision_core import Config,kernels,ml_negative

BASE=Path(__file__).resolve().parent
OUT=BASE/'supplemental_results'
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
    'font.size':9,'axes.grid':True,'grid.alpha':.2,'savefig.dpi':220,
    'pdf.fonttype':42,'ps.fonttype':42})

def save(fig,name):
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(FIG/(name+'.'+ext),bbox_inches='tight')
    plt.close(fig)

def main():
    s=pd.read_csv(OUT/'sensitivity_summary.csv')
    fig,axes=plt.subplots(2,3,figsize=(9,5.2))
    for row,alpha in enumerate([.2,.8]):
        for col,(variable,label) in enumerate([('REL_f','Source relative error'),
                    ('REL_phi','Initial-value relative error'),('iter','Fixed-point iterations')]):
            ax=axes[row,col]
            for method,ls,name in [('component','-','Nonlinear componentwise'),('linear','--','Ignore nonlinearity')]:
                q=s[(s.study=='rho')&(s.alpha==alpha)&(s.method==method)].sort_values('rho')
                ax.errorbar(q.rho,q[variable+'_mean'],yerr=q[variable+'_sd'],
                    fmt='o'+ls,capsize=2,markersize=3,label=name)
            ax.set(xscale='symlog',xlabel=r'Nonlinearity amplitude $\rho$',ylabel=label)
            ax.set_xscale('symlog',linthresh=1e-4)
            ax.set_title(r'$\alpha='+str(alpha)+'$')
            if row==0 and col==0:ax.legend(fontsize=7)
    save(fig,'rho_sensitivity')
    fig,axes=plt.subplots(1,3,figsize=(9,2.8))
    for col,(variable,label) in enumerate([('REL_f','Source relative error'),
                ('REL_phi','Initial-value relative error'),('iter','Fixed-point iterations')]):
        for alpha in [.2,.8]:
            q=s[(s.study=='time_ratio')&(s.alpha==alpha)].sort_values('t0')
            axes[col].errorbar(q.t0,q[variable+'_mean'],yerr=q[variable+'_sd'],fmt='o-',
                markersize=3,capsize=2,label=r'$\alpha='+str(alpha)+'$')
        axes[col].set(xlabel=r'Observation-time ratio $t_0/T$',ylabel=label)
        axes[col].legend(fontsize=8)
    save(fig,'time_ratio_sensitivity')
    r=pd.read_csv(OUT/'residual_curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(8,5.6))
    for col,alpha in enumerate([.2,.8]):
        q=r[r.alpha==alpha].sort_values('beta');selected=float(q.selected_beta.iloc[0])
        for row in [0,1]:
            ax=axes[row,col]
            cols=['fixed_f','fixed_phi'] if row==0 else ['rhoF','rhoPhi']
            labels=['Frozen source channels','Frozen initial channels'] if row==0 else ['Coupled source equation','Coupled initial equation']
            for name,label in zip(cols,labels):ax.loglog(q.beta,q[name],label=label)
            ax.axvline(selected,color='.3',ls=':',label='Selected parameter')
            if row==1:ax.axhline(q.target.iloc[0],color='k',ls='--',label='Heuristic target')
            ax.set(xlabel=r'Equal parameter $\beta$',ylabel='Residual norm',
                title=r'$\alpha='+str(alpha)+'$'+(' (frozen state)' if row==0 else ' (recomputed state)'))
            ax.legend(fontsize=7)
    save(fig,'residual_diagnostics')
    coeff=pd.read_csv(OUT/'spectral_coefficients.csv')
    cert=json.loads((BASE/'effective_constants.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,2,figsize=(8,3.1))
    bounds=[]
    for ax,alpha in zip(axes,[.2,.8]):
        q=coeff[coeff.alpha==alpha]
        c=next(z for z in cert['constants'] if float(z['alpha'])==alpha)
        ga=float(c['C2_gamma_interval'][1]);talpha=.5**alpha
        c5=2**alpha;c4=1/(ga*(4+10*talpha));c6=1/(ga*14)
        a0=float(ml_negative(alpha,np.array([2.5*talpha]))[0]);at=float(ml_negative(alpha,np.array([2.5]))[0])
        c8=(1-a0)/10;c9=(1-at)/10
        c16=min(c4,c6,c8,c9)/c5;c17=float(c['C17_upper'])
        for j in range(1,5):ax.loglog(q.n,q[f'abs_a{j}'],label=fr'$|a_{{n,{j}}}|$')
        ax.loglog(q.n,c16*q['lambda'],'k--',lw=1,label=r'$C_{16}\lambda_n$')
        ax.loglog(q.n,c17*q['lambda'],'k:',lw=1,label=r'$C_{17}\lambda_n$')
        ax.set(xlabel='Mode index n',ylabel='Absolute inversion coefficient',title=r'$\alpha='+str(alpha)+'$')
        ax.legend(fontsize=7,ncol=2)
        bounds.append({'alpha':alpha,'C16_plotted_lower':c16,'C17_plotted_upper':c17})
    save(fig,'spectral_coefficients')
    (OUT/'spectral_plot_bounds.json').write_text(json.dumps(bounds,indent=2),encoding='utf-8')

if __name__=='__main__':main()

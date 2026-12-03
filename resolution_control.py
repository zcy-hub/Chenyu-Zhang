"""Direct resolution check and paired same-grid control for all examples."""
from supplemental_sweeps import *

def run():
    cfg=Config();checks=[];rows=[]
    for alpha in [.2,.8]:
        K=kernels(alpha,100,80,cache_dir=CACHE)
        for j in [1,2,3]:
            ex=example(j);Uc,info=forward(ex,cfg,K)
            fine=replace(cfg,Nx=4001,Nmodes=400,Nt=640)
            super_cfg=replace(cfg,Nx=8001,Nmodes=800,Nt=1280)
            Uf,_=forward(ex,fine,kernels(alpha,400,640,cache_dir=CACHE))
            Us,_=forward(ex,super_cfg,kernels(alpha,800,1280,cache_dir=CACHE))
            g,h=Uc[:,40],Uc[:,-1];gf,hf=Uf[::4,320],Uf[::4,-1]
            gs,hs=Us[::8,640],Us[::8,-1]
            checks.append({'alpha':alpha,'example':j,'rho':ex.rho,
                'coarse_fine_g_abs':float(l2(g-gf,cfg.L)),
                'coarse_fine_h_abs':float(l2(h-hf,cfg.L)),
                'fine_super_g_abs':float(l2(gf-gs,cfg.L)),
                'fine_super_h_abs':float(l2(hf-hs,cfg.L)),
                'fine_super_g_relative':float(l2(gf-gs,cfg.L)/l2(gs,cfg.L)),
                'fine_super_h_relative':float(l2(hf-hs,cfg.L)/l2(hs,cfg.L))})
            save_csv('resolution_checks.csv',checks)
            for rep in range(20):
                # Exactly the main study seed for epsilon index 1 (.005).
                seed=20261203+int(alpha*100)*1000000+j*100000+1000+rep
                gd,hd,delta,combined=noise_pair(g,h,.005,seed,cfg.L)
                best,diag=choose_grid(gd,hd,ex,cfg,K,np.logspace(-12,-2,101),combined)
                rec=best['rec'];info=best['info']
                rows.append({'alpha':alpha,'example':j,'epsilon':.005,
                    'replicate':rep+1,'seed':seed,'data_grid':'same_as_inverse',
                    'beta':best['beta'],**errors(rec,ex,cfg),**info,
                    'seconds':best['search_seconds']})
            save_csv('same_grid_raw.csv',rows)
            print(f'resolution and same-grid control alpha={alpha} ex={j} complete',flush=True)
    save_csv('same_grid_summary.csv',summarize(rows,['alpha','example','epsilon','data_grid']))
    (OUT/'resolution_metadata.json').write_text(json.dumps({
        'grids':[{'Nx':1001,'Nmodes':100,'Nt':80},
                 {'Nx':4001,'Nmodes':400,'Nt':640},
                 {'Nx':8001,'Nmodes':800,'Nt':1280}],
        'control_epsilon':.005,'repetitions':20,
        'paired_with':'results/main_all_raw.csv, component, epsilon=.005',
        'purpose':'distinguish a same-discretization control from independent forward data',
        'not_a_rigorous_error_bound':True},indent=2),encoding='utf-8')

if __name__=='__main__':run()

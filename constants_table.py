from pathlib import Path
from decimal import Decimal as D, ROUND_CEILING
import csv,json

p=Path(__file__).parent
a=json.loads((p/'effective_constants.json').read_text(encoding='utf-8'))

def upper(x):
    if x is None:return ''
    x=D(x)
    if not x:return '0'
    return str(x.quantize(D(1).scaleb(x.adjusted()-5),rounding=ROUND_CEILING))

def tex(x):
    if x=='':return '--'
    v=D(x)
    if abs(v)>=D('1e5') or 0<abs(v)<D('.001'):
        mant,exponent=f'{v:E}'.split('E')
        return mant+r'\times10^{'+str(int(exponent))+'}'
    return f'{v:f}'.rstrip('0').rstrip('.') if '.'in f'{v:f}'else f'{v:f}'

rows=[]
for row in a['constants']:
    for ex in row['examples']:
        for r in ex['amplitudes']:
            k=upper(r['K_alpha_upper'])
            if ex['example']!=1:k=str(D(r['nonlin_amplitude'])/D(row['alpha']))
            rows.append([row['alpha'],ex['example'],r['nonlin_amplitude'],k,
                         upper(r['contraction_upper']),upper(r['C23_upper']),
                         upper(r['total_absorption_upper']),r['sufficient_conditions_certified']])
with (p/'effective_constants_table.csv').open('w',newline='',encoding='utf-8-sig')as f:
    w=csv.writer(f)
    w.writerow(['alpha','example','amplitude','K_alpha_upper','contraction_upper','C23_upper','theta_upper','certified'])
    w.writerows(rows)

body=[r'\begin{table}[htbp]',r'\centering\footnotesize',r'\begin{tabular}{ccrrrrr}',r'\toprule',
      r'$\alpha$ & Example & $\rho$ & $\mathcal K_\alpha(1)$ & $C_{21}\mathcal K_\alpha(1)$ & $C_{23}$ & $\theta$\\',r'\midrule']
for row in rows:
    if row[2]not in ['0.0001','0.01']:continue
    body.append(' & '.join([row[0],f'5.{row[1]}']+['$'+tex(x)+'$'for x in row[2:7]])+r'\\')
body += [r'\bottomrule',r'\end{tabular}',
         r'\caption{Continuous-spectrum sufficient constants. Entries for $C_{21}\mathcal K_\alpha(1)$, $C_{23}$ and $\theta$ are upper bounds rounded upward; the chosen constant $k$ determines $\mathcal K_\alpha(1)$. Both smallness conditions are certified at $\rho=10^{-4}$ and are not certified at the former amplitude $10^{-2}$. Failure of these sufficient bounds is not a divergence assertion.}',r'\label{tab:effective-constants}',r'\end{table}']
(p/'effective_constants_table.tex').write_text('\n'.join(body)+'\n',encoding='utf-8')
for row in rows:
    if row[2]=='0.01':print(row)

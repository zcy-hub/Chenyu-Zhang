"""Continuous-spectrum sufficient bounds with outward-rounded Decimal arithmetic.

Only the Python standard library is needed. This program never edits main.tex.
The C10 certificate is a finite positive lower sum, not a spectral-mode scan.
"""
from decimal import Decimal as D, getcontext
from pathlib import Path
import argparse, json, math, time

getcontext().prec=55

def dn(x): return x.next_minus()
def up(x): return x.next_plus()

class I:
    def __init__(self, lo, hi=None):
        self.lo=lo if isinstance(lo,D) else D(str(lo))
        self.hi=self.lo if hi is None else (hi if isinstance(hi,D) else D(str(hi)))
    @staticmethod
    def of(x): return x if isinstance(x,I) else I(x)
    def __add__(self,other):
        b=I.of(other);return I(dn(self.lo+b.lo),up(self.hi+b.hi))
    __radd__=__add__
    def __neg__(self): return I(-self.hi,-self.lo)
    def __sub__(self,other): return self+(-I.of(other))
    def __rsub__(self,other): return I.of(other)+(-self)
    def __mul__(self,other):
        b=I.of(other); v=[self.lo*b.lo,self.lo*b.hi,self.hi*b.lo,self.hi*b.hi]
        return I(dn(min(v)),up(max(v)))
    __rmul__=__mul__
    def __truediv__(self,other):
        b=I.of(other)
        if b.lo<=0<=b.hi: raise ZeroDivisionError('Interval contains zero')
        v=[1/b.lo,1/b.hi]
        return self*I(dn(min(v)),up(max(v)))
    def __rtruediv__(self,other): return I.of(other)/self
    def exp(self): return I(dn(self.lo.exp()),up(self.hi.exp()))
    def ln(self): return I(dn(self.lo.ln()),up(self.hi.ln()))
    def sqrt(self): return I(dn(self.lo.sqrt()),up(self.hi.sqrt()))
    def bounds(self): return [str(self.lo),str(self.hi)]

PI=I('3.14159265358979323846264338327950288419716939937510',
     '3.14159265358979323846264338327950288419716939937511')
E=I(1).exp()
LOG10=I(10).ln()
SQRT5=I(5).sqrt()
SIN_PI_OVER_5=(10-2*SQRT5).sqrt()/4
COS_PI_OVER_5=(1+SQRT5)/4

def integral_enclosures(alpha_string, cells, with_c10=True):
    """Gamma(alpha) enclosure and a global C10 lower certificate.

    Partition [10^-10,100] into log-equidistant cells; omit positive C10
    tails. Gamma includes the first cell [0,10^-10] and a tail upper bound.
    """
    alpha=I(alpha_string)
    cosine=COS_PI_OVER_5 if alpha_string=='0.2' else -COS_PI_OVER_5
    q1=I('2.5')
    def point(j):
        log_s=(-10+I(12)*j/cells)*LOG10
        return log_s.exp(),(alpha*log_s).exp()
    def difference(s): return (-I('.5')*s).exp()-(-s).exp()
    def denominator(power):
        v=power/q1
        return 1+2*cosine*v+v*v
    previous, previous_power=point(0)
    previous_d=difference(previous)
    previous_exp=(-previous).exp()
    previous_den=denominator(previous_power)
    # For t in [0,s0], exp(-s0)<=exp(-t)<=1.
    gamma_lower=((previous_exp*previous_power)/alpha).lo
    gamma_upper=(previous_power/alpha).hi
    c10_sum=D(0)
    for j in range(1,cells+1):
        current,power=point(j)
        weight=(power-previous_power)/alpha
        current_d=difference(current)
        current_exp=(-current).exp()
        current_den=denominator(power)
        gamma_lower=dn(gamma_lower+(current_exp*weight).lo)
        gamma_upper=up(gamma_upper+(previous_exp*weight).hi)
        if with_c10:
            min_d=min(previous_d.lo,current_d.lo)
            max_den=max(D(1),previous_den.hi,current_den.hi)
            term=I(min_d)*I(weight.lo)/I(max_den)
            c10_sum=dn(c10_sum+term.lo)
        previous,previous_power= current,power
        previous_d,previous_exp,previous_den=current_d,current_exp,current_den
    # Since alpha<1, t^(alpha-1) is decreasing for t>=100.
    gamma_upper=up(gamma_upper+((previous_power/previous)*previous_exp).hi)
    gamma=I(gamma_lower,gamma_upper)
    c10_bound=(I('.1')*SIN_PI_OVER_5/PI*I(c10_sum)).lo if with_c10 else None
    return gamma,c10_bound

def gamma_base(alpha,r,parts):
    x=D(1)+D(alpha)*r
    integer=int(x)
    fraction=x-integer
    if fraction==0:
        return I(math.factorial(integer-1))
    value=parts[str(fraction.normalize())]
    for j in range(integer):value=value*I(fraction+j)
    return value

def positive_mittag_leffler(alpha,z_upper,parts):
    """Enclose E_(m/5)(z) by five positive series and geometric tails.

    For k=5q+r the next-term ratio is
      z^5/prod_{j=1}^m(m*q+alpha*r+j).
    Ratios decrease in q. No alternating cancellation is involved.
    """
    m=1 if alpha=='0.2'else 4
    z=I(z_upper)
    z5=I(1)
    for _ in range(5):z5=z5*z
    total=I(0);terms=0
    for r in range(5):
        term=1/gamma_base(alpha,r,parts)
        for _ in range(r):term=term*z
        subtotal=I(0)
        for q in range(10000):
            subtotal=subtotal+term;terms+=1
            den=I(1)
            for j in range(1,m+1):den=den*I(D(m*q)+D(alpha)*r+j)
            ratio=z5/den
            next_term=term*ratio
            if ratio.hi<D('.5'):
                tail=(I(next_term.hi)/(1-I(ratio.hi))).hi
                if tail<subtotal.lo*D('1e-35'):
                    total=total+I(subtotal.lo,up(subtotal.hi+tail))
                    break
            term=next_term
        else:raise RuntimeError('Positive ML series did not converge')
    return total,terms

def constants(alpha_string,gamma,c10_lower):
    alpha=I(alpha_string)
    c5=(-alpha*I('.5').ln()).exp()
    c3=1/gamma+alpha/E
    # The improved numerator estimate removes the former factor 10.
    c17=I(max(D(1),c5.hi))/I(c10_lower)
    c20=c3*I(max(D(4),c17.hi))
    return dict(alpha=alpha,gamma=gamma,C3=c3,C5=c5,C7=I(1),
                C10_lower=I(c10_lower),C17_upper=I(c17.hi),
                C20_upper=I(c20.hi),C21_upper=I((11*c20).hi),C22=I(4))

def evaluate(c,amplitude,lipschitz):
    rho=I(amplitude); lip=I(lipschitz)
    K=rho*lip/c['alpha']
    contraction=c['C21_upper']*K
    z=c['C20_upper']*rho*lip*c['gamma']
    if z.hi<D('.1'):
        # Gamma(1+alpha*m)>=exp(-1), hence E_alpha(z)<=1+e*z/(1-z).
        ml=1+E*I(z.hi)/(1-I(z.hi))
        C23=c['C22']*ml
        theta=4*c['C20_upper']*K*C23
        theta_upper=str(theta.hi)
        method='elementary_geometric_upper'
        series_terms=0
    else:
        ml,series_terms=positive_mittag_leffler(str(c['alpha'].lo),z.hi,c['gamma_parts'])
        C23=c['C22']*I(ml.hi)
        theta=4*c['C20_upper']*K*C23
        theta_upper=str(theta.hi)
        method='five_positive_residue_class_series_with_geometric_tails'
    return dict(nonlin_amplitude=str(amplitude),lipschitz_upper=str(lipschitz),
                K_alpha_upper=str(K.hi),contraction_upper=str(contraction.hi),
                gronwall_argument_upper=str(z.hi),
                C23_upper=None if C23 is None else str(C23.hi),
                total_absorption_upper=theta_upper,
                gronwall_factor_bound_method=method,positive_series_terms=series_terms,
                sufficient_conditions_certified=(contraction.hi<1 and theta is not None and theta.hi<1),
                interpretation='An upper bound >=1 is failure to certify, not proof of nonexistence or divergence.')

def certified_threshold(c,lip):
    lo=D(0);hi=D('.01')
    for _ in range(70):
        mid=(lo+hi)/2
        if evaluate(c,mid,lip)['sufficient_conditions_certified']:lo=mid
        else:hi=mid
    # Return a strict sufficient value below the rounded-bound crossing.
    return str(dn(lo*D('.999')))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cells',type=int,default=8192)
    args=parser.parse_args()
    started=time.time()
    data={}; intervals={}
    for alpha in ['0.2','0.8']:
        gamma,c10=integral_enclosures(alpha,args.cells)
        # Deliberately round the C10 certificate down to five decimal places.
        rounded=(c10*100000).to_integral_value(rounding='ROUND_FLOOR')/100000
        intervals[alpha]=gamma
        data[alpha]=constants(alpha,gamma,rounded)
        data[alpha]['raw_finite_sum_lower']=str(c10)
        print('Finished alpha',alpha,'C10 lower',rounded,'elapsed',round(time.time()-started,2),flush=True)
    for alpha in ['0.4','0.6']:
        gamma,_=integral_enclosures(alpha,args.cells,with_c10=False)
        intervals[alpha]=gamma
    for c in data.values():c['gamma_parts']=intervals
    for alpha in data:
        assert intervals['0.8' if alpha=='0.2' else '0.2'].lo>1
        assert (I(alpha)*intervals[alpha]).hi<1
    lips=[(9/(8*I(3).sqrt())).hi,D(1),D(1)]
    results=[]
    for alpha,c in data.items():
        row=dict(alpha=alpha,C1=1,C2_gamma_interval=intervals['0.8'if alpha=='0.2'else'0.2'].bounds(),
                 gamma_alpha_interval=c['gamma'].bounds(),C3_upper=str(c['C3'].hi),
                 C5_upper=str(c['C5'].hi),C7=1,C10_finite_sum_lower=c['raw_finite_sum_lower'],
                 C10_certificate_used=str(c['C10_lower'].lo),C17_upper=str(c['C17_upper'].hi),
                 C20_upper=str(c['C20_upper'].hi),C21_upper=str(c['C21_upper'].hi),C22=4,
                 all_scalar_G_lipschitz_1_amplitude_threshold=certified_threshold(c,D(1)),examples=[])
        for example,lip in enumerate(lips,1):
            row['examples'].append(dict(example=example,lipschitz_upper=str(lip),
                certified_amplitude_threshold=certified_threshold(c,lip),
                amplitudes=[evaluate(c,rho,lip)for rho in ['0.00001','0.0001','0.001','0.01']]))
        results.append(row)
    source_info=dict(
        example_51=dict(spectral_regularity='Finite sine sum; all p>0.',
            common_H4_norm_exact_formula='sqrt(pi*(0.55^2*2^8+0.18^2*3^8))',
            common_H4_norm_diagnostic=math.sqrt(math.pi*(.55**2*2**8+.18**2*3**8)),
            prescribed_p=4,prescribed_E=math.sqrt(math.pi*(.55**2*2**8+.18**2*3**8)),
            prescribed_E_expression='sqrt(pi*(0.55^2*2^8+0.18^2*3^8))',
            conservative_rounded_bound=31,rule='mu=eta=(delta/E)^(2/3)',rate_exponent='2/3'),
        example_52=dict(spectral_regularity='p<3/2, not p>=3/2; slope jumps yield n^-2 sine coefficients.',
            common_H1_norm_exact_formula='0.45*sqrt(pi)',common_H1_norm_diagnostic=.45*math.sqrt(math.pi),
            prescribed_p=1,prescribed_E=.45*math.sqrt(math.pi),prescribed_E_expression='0.45*sqrt(pi)',
            conservative_rounded_bound='.8',rule='mu=eta=(delta/E)^(4/3)',rate_exponent='1/3'),
        example_53=dict(source_endpoints=[.55*math.exp(-(.85*math.pi)**2/.35)+.32*math.exp(-(1.45*math.pi)**2/.22),
            .55*math.exp(-(1.15*math.pi)**2/.35)+.32*math.exp(-(.55*math.pi)**2/.22)],
            source_spectral_regularity='p<1/2 only for the stated continuous Gaussian source, because endpoint traces are nonzero.',
            initial_spectral_regularity='p<5/2 in general: initial value vanishes at endpoints, but its second derivative does not.',
            zeroing_endpoint_grid_values='Changing endpoint samples does not change the continuous L2 function or its sine coefficients, and does not enforce continuous trace compatibility.',
            prescribed_p='.25',prescribed_E=5,
            BV_source_norm_upper=2**.75*math.sqrt(3/math.pi)*1.74,
            BV_initial_norm_upper=2**.75*math.sqrt(3/math.pi)*(1.5+.75*math.sqrt(.55*math.pi)),
            BV_proof='|w_n|<=sqrt(2/L)*S*L/(pi*n), S=|w(0)|+|w(L)|+TV(w). At p=.25, sum n^-1.5<=3. For f, S<=1.74; for phi, S<=1.5+.75*sqrt(.55*pi). Both H_D^.25 norms are below 5.',
            rule='mu=eta=(delta/5)^(16/9)',rate_exponent='1/9',
            recommendation='Retain as a low-regularity illustration, or explicitly alter the continuous profile and rerun. Do not treat finite-grid H4 norm as a continuum source bound.'),
        practical_rule='Use absolute delta. The manufactured exact pair supplies an independently prescribed bound E for a theorem-validation test; do not choose p or E by minimizing reconstruction error.')
    out=dict(method='Outward-rounded 55-digit Decimal interval arithmetic with an analytic global finite-sum lower bound; not a finite-mode certificate.',
             geometry=dict(L='2*pi',lambda1='.25',r='1.5',q1='2.5',t0='.5',T='1'),
             partition=dict(cells=args.cells,formula='s_j=10^(-10+12*j/J), j=0,...,J; ignored C10 tails are positive.'),
             gamma_fraction_enclosures={x:v.bounds()for x,v in intervals.items()},
             constants=results,source_conditions=source_info,
             sources=[dict(title='Boudabsa and Simon 2021, Proposition 4',url='https://www.mdpi.com/2227-7390/9/3/217'),
                      dict(title='Mainardi 2020, equations 17-18',url='https://www.mdpi.com/1099-4300/22/12/1359')],
             elapsed_seconds=time.time()-started)
    output=Path(__file__).with_name('effective_constants.json')
    output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    for row in results:
        print('alpha',row['alpha'],'C17',row['C17_upper'],'C20',row['C20_upper'])
        for ex in row['examples']:
            z=ex['amplitudes'][1]
            print('ex',ex['example'],'rho=1e-4','K',z['K_alpha_upper'],'contraction',z['contraction_upper'],'theta',z['total_absorption_upper'])
    print('Wrote',output.name,'elapsed',round(time.time()-started,2))

if __name__=='__main__':main()

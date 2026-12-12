#!/usr/bin/env python3
"""Render audited scientific equations; no experimental imagery is altered."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


EQUATIONS = {
    'gci_depth': r'r_v(x)=\frac{|z_v(x)-D_v(\pi_v(x))|}{D_v(\pi_v(x))}',
    'gci_weight': r'w_v(x)=\left[\max\left(1-\left(\frac{r_v(x)}{\tau_d}\right)^2,0\right)\right]^2',
    'gci_novelty': r'n_v(x)=1-\exp\!\left(-\frac{d_v(x)^2}{2\sigma_c^2}\right)',
    'gci_score': r's(x)=\frac{1}{|\mathcal{V}_x|}\sum_{v\in\mathcal{V}_x}w_v(x)n_v(x),\quad |\mathcal{V}_x|\geq 2',
    'egd_error': r'e_v(p)=\frac{1}{3}\|\hat I_v(p)-I_v(p)\|_1',
    'egd_mask': r'H_v=\{p:e_v(p)>Q_{0.75}(e_v)\}',
    'egd_ratio': r'q_{iv}=\frac{\sum_{p\in H_v}a_{iv}(p)}{\sum_{p\in\Omega_v}a_{iv}(p)}',
    'egd_area': r'\rho_v=\frac{|H_v|}{|\Omega_v|},\quad a_{iv}(p)=\alpha_{iv}(p)T_{iv}(p)',
    'egd_vote': r'b_{iv}=\mathbf{1}[q_{iv}>\rho_v+\epsilon]',
    'egd_gate': r'D_i=\mathbf{1}\!\left[\sum_v b_{iv}\geq2\right]\wedge\mathbf{1}[g_i\geq\tau_g]',
    'dpp_score': r'\widetilde S_i=\operatorname{MinMax}_i\!\left(\sum_v L_v C_{iv}\right)',
    'dpp_loss': r'L_v=\max\{0,\;0.8L_1+0.2(1-\operatorname{SSIM})\}',
    'dpp_candidates': r'\mathcal{B}=\{i:(\widetilde S_i>0.9)\vee(o_i<0.1)\}',
    'dpp_protected': r'\mathcal{P}=\operatorname{Survive}(\mathcal{P}_{\mathrm{clone}}\cup\mathcal{P}_{\mathrm{split}})',
    'dpp_delete': r'\mathcal{R}=\mathcal{B}\setminus\mathcal{P}',
}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'mathtext.fontset':'stix','font.family':'STIXGeneral'})
    for name,formula in EQUATIONS.items():
        color={'gci':'#082b66','egd':'#61449b','dpp':'#126f65'}[name.split('_')[0]]
        fig=plt.figure(figsize=(12,1.2),dpi=300)
        fig.text(.01,.5,'$'+formula+'$',fontsize=26,va='center',color=color)
        fig.savefig(args.output/(name+'.png'),bbox_inches='tight',pad_inches=.045,transparent=True)
        plt.close(fig)
    (args.output/'equations.json').write_text(json.dumps(EQUATIONS,indent=2)+'\n')


if __name__=='__main__':main()

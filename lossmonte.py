from pathlib import Path
import argparse
import csv
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'result_01_loss_estimation'
OUT.mkdir(parents=True,exist_ok=True)
R=np.array([
 [2,0,0,0], # C1(T1)
 [2,0,0,0], # C1(T2) -- distinct observation, same success law
 [2,2,0,0], # C2
 [2,2,2,0], # C3
 [0,0,0,2], # C4
 [1,1,1,1], # L1
 [1,1,1,1], # L2
 [1,1,1,1], # L3
],dtype=float)
N_SETTINGS=len(R)
N_PER_SETTING_FOR_SWEEP=1000
ETA_GRID=np.linspace(0.10,0.99,100)
ETA_TRUE=np.full(4,.90)
N_VALUES=np.array([50,100,200,500,1000,2000,5000,10000,100000],dtype=int)
SEED=20261109


def succ_prob(eta):
    eta=np.asarray(eta,dtype=float)
    return np.exp(R@np.log(eta))


def eta_fim(eta,attempts):
    eta=np.asarray(eta,dtype=float)
    if np.any(eta<=0) or np.any(eta>=1):
        raise ValueError('For the standard interior CRB, require 0<eta_k<1')
    n=np.broadcast_to(np.asarray(attempts,dtype=float),(N_SETTINGS,))
    s=succ_prob(eta)
    ds=s[:,None]*R/eta
    F=ds.T @ ((n/(s*(1-s)))[:,None]*ds)
    return (F+F.T)/2


def eta_crb(eta,attempts):
    F=eta_fim(eta,attempts)
    eig=np.linalg.eigvalsh(F)
    if eig[0]<=0:
        raise ArithmeticError('Eta FIM is not positive definite')
    return np.diag(np.linalg.solve(F,np.eye(4)))


def cyclic_initialization(y,n):
    """Use cyclic ratios only for initialization, NOT the final joint MLE."""
    s1=np.clip((y[0]+y[1])/(n[0]+n[1]),1e-8,1-1e-8)
    s2=np.clip(y[2]/n[2],1e-8,1-1e-8)
    s3=np.clip(y[3]/n[3],1e-8,1-1e-8)
    s4=np.clip(y[4]/n[4],1e-8,1-1e-8)
    return np.clip(np.sqrt([s1,s2/s1,s3/s2,s4]),.10,.999)


def mle_eta(y,n):
    """Constrained JOINT MLE using all eight binomial success counts."""
    n=np.asarray(n,dtype=float)
    y=np.asarray(y,dtype=float)
    def obj(x):
        s=np.exp(R@x)
        # eta <= (1-eps) prevents probabilities of one at finite samples.
        s=np.clip(s,1e-300,1-1e-14)
        loglik=np.sum(y*np.log(s)+(n-y)*np.log1p(-s))
        g=-(R.T@((y-n*s)/(1-s)))
        scale=np.sum(n)
        return -loglik/scale,g/scale
    bounds=[(np.log(1e-4),np.log(1-1e-8))]*4
    starts=[np.log(cyclic_initialization(y,n)),np.log(np.full(4,.85))]
    best=None
    for x0 in starts:
        res=minimize(obj,x0,method='L-BFGS-B',jac=True,bounds=bounds,
                     options={'maxiter':500,'gtol':1e-9,'ftol':1e-13,'maxls':40})
        if np.all(np.isfinite(res.x)) and np.isfinite(res.fun):
            if best is None or res.fun<best.fun:
                best=res
        if res.success:
            break
    if best is None:
        raise RuntimeError('No finite estimate from optimization')
    if not best.success and np.linalg.norm(obj(best.x)[1],ord=np.inf)>1e-5:
        raise RuntimeError('Joint eta MLE failed to converge: '+str(best.message))
    return np.exp(best.x)


def sweep_figure():
    curves=[]
    for e in ETA_GRID:
        curves.append(eta_crb(np.full(4,e),N_PER_SETTING_FOR_SWEEP))
    curves=np.array(curves)
    fig,ax=plt.subplots(figsize=(7.2,5.0))
    markers=['o','s','^','D']
    for k in range(4):
        ax.plot(ETA_GRID,curves[:,k],
                label=rf'$\eta_{{{k+1}}}$',
                linewidth=2,marker=markers[k],markersize=5,
                markevery=10)
    ax.set_xlabel(r'True common link transmissivity $\eta$',fontsize=20)
    ax.set_ylabel(r'$\mathrm{CRB}(\eta_k)$',fontsize=20)
    ax.set_yscale('log');ax.grid(True,alpha=.25)
    ax.tick_params(labelsize=20)
    ax.legend(fontsize=20,ncol=2)
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'loss_crb_vs_eta.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    with (OUT/'loss_crb_vs_eta.csv').open('w',newline='') as fp:
        wr=csv.writer(fp);wr.writerow(['eta_true']+[f'CRB_eta{k}' for k in range(1,5)])
        for e,row in zip(ETA_GRID,curves): wr.writerow([e,*row])


def monte_carlo_figure(trials):
    rng=np.random.default_rng(SEED)
    mse=np.empty((len(N_VALUES),4))
    crbs=np.empty_like(mse)
    for i,N in enumerate(N_VALUES):
        attempts=np.full(N_SETTINGS,N,dtype=int)
        crbs[i]=eta_crb(ETA_TRUE,attempts)
        estimates=np.empty((trials,4))
        for t in range(trials):
            succ=rng.binomial(attempts,succ_prob(ETA_TRUE))
            estimates[t]=mle_eta(succ,attempts)
        mse[i]=np.mean((estimates-ETA_TRUE)**2,axis=0)
        print('N/setting=',N,'MSE/CRB=',np.round(mse[i]/crbs[i],3),flush=True)
    fig,ax=plt.subplots(figsize=(7.8,5.4))
    mle_lines=[]
    crb_lines=[]
    labels=[rf'$\eta_{{{k+1}}}$' for k in range(4)]
    for k in range(4):
        ln,=ax.loglog(N_VALUES,mse[:,k],marker=['o','s','^','D'][k],
                      markersize=5,linewidth=2,label=labels[k])
        crb_ln,=ax.loglog(N_VALUES,crbs[:,k],color=ln.get_color(),linestyle='--',
                          linewidth=2,label=labels[k])
        mle_lines.append(ln)
        crb_lines.append(crb_ln)
    ax.set_xlabel('Number of probing attempts per setting, $N$',fontsize=20)
    ax.set_ylabel('MSE and CRB',fontsize=20)
    ax.tick_params(labelsize=20);ax.grid(True,alpha=.25)
    # Keep BOTH legends visible; the second ax.legend otherwise replaces the first.
    legend_mle=ax.legend(mle_lines,labels,loc='lower left',ncol=2,
                         title='MLEs',fontsize=20,title_fontsize=20,
                         frameon=True,handlelength=1.5,
                         columnspacing=0.9,borderpad=0.35)
    ax.add_artist(legend_mle)
    ax.legend(crb_lines,labels,loc='upper right',ncol=2,
              title='CRBs',fontsize=20,title_fontsize=20,
              frameon=True,handlelength=1.5,
              columnspacing=0.9,borderpad=0.35)
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'loss_mle_mse_vs_attempts.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    with (OUT/'loss_mse_crb.csv').open('w',newline='') as fp:
        wr=csv.writer(fp);wr.writerow(['N_attempts_per_setting','eta_index','true_eta',
                                       'MSE','CRB','MSE_over_CRB','trials'])
        for i,N in enumerate(N_VALUES):
            for k in range(4):
                wr.writerow([N,k+1,ETA_TRUE[k],mse[i,k],crbs[i,k],
                             mse[i,k]/crbs[i,k],trials])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trials',type=int,default=2000)
    args=parser.parse_args()
    if args.trials<2: parser.error('Use at least 2 trials')
    F=eta_fim(ETA_TRUE,np.full(N_SETTINGS,N_PER_SETTING_FOR_SWEEP))
    print('Eta FIM rank:',np.linalg.matrix_rank(F),'/4')
    print('True eta:',ETA_TRUE,'CRB at 1000 attempts per setting:',
          eta_crb(ETA_TRUE,1000))
    sweep_figure()
    monte_carlo_figure(args.trials)
    print('Saved',OUT.resolve())

if __name__=='__main__':
    main()
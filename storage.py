from pathlib import Path
import csv
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'result_03_storage_gap'
OUT.mkdir(exist_ok=True, parents=True)


def settings(L, delta_t=1.0):
    """2L settings: L cyclic, L-1 linear, and repeated C1 at time 1+delta_t.

    At L=4: C1=1, C2=1.2, C3=1.4, C4=1.1,
    L1=1.6, L2=1.8, L3=2.0, C1'=1+delta_t.

    Rows of a and c give link and node-quality exponents, respectively.
    Link success-count exponents r are 2 on each used cyclic link, and 1
    on each link for linear probes (local additional pair is deterministic).
    """
    if L < 2 or delta_t <= 0:
        raise ValueError('L must be >=2 and delta_t must be >0')
    names, aa, cc, rr, ts, cyclic = [], [], [], [], [], []

    def add(name, a, c, t, bell):
        a = np.asarray(a, dtype=float)
        c = np.asarray(c, dtype=float)
        names.append(name)
        aa.append(a)
        cc.append(c)
        rr.append(a.copy() if bell else np.ones(L))
        ts.append(float(t))
        cyclic.append(bool(bell))

    for r in range(1, L):
        a = np.zeros(L)
        a[:r] = 2
        c = np.zeros(L-1)
        c[:r-1] = 2
        c[r-1] = 1
        add(f'C{r}', a, c, 1 + 0.2*(r-1), True)

    a = np.zeros(L)
    a[-1] = 2
    c = np.zeros(L-1)
    c[-1] = 1
    add(f'C{L}', a, c, 1.1, True)

    for r in range(1, L):
        a = np.ones(L)
        c = np.ones(L-1)
        c[r-1] = 3  # selected node: auxiliary Werner pair + two BSMs
        add(f'L{r}', a, c, 1.4 + 0.2*r, False)

    a = np.zeros(L)
    a[0] = 2
    c = np.zeros(L-1)
    c[0] = 1
    add('C1_repeated', a, c, 1+delta_t, True)

    return (names, np.vstack(aa), np.vstack(cc), np.vstack(rr),
            np.asarray(ts), np.asarray(cyclic))


def expected_fim(L, w, b, gamma, eta, attempts, delta_t=1.0):
    """Expected FIM for (w,b,Gamma), conditioned on state-independent heralding.

    attempts is a scalar or a vector of length 2L.
    """
    names, a, c, r, t, bell = settings(L, delta_t)
    w = np.broadcast_to(np.asarray(w, dtype=float), (L,))
    b = np.broadcast_to(np.asarray(b, dtype=float), (L-1,))
    eta = np.broadcast_to(np.asarray(eta, dtype=float), (L,))
    attempts = np.broadcast_to(np.asarray(attempts, dtype=float), (2*L,))
    if not (np.all((w > 0) & (w < 1)) and
            np.all((b > 0) & (b < 1)) and
            np.all((eta > 0) & (eta <= 1)) and gamma >= 0 and
            np.all(attempts > 0)):
        raise ValueError('Parameters outside allowed domains')

    theta = np.exp(a @ np.log(w) + c @ np.log(b) - gamma*t)
    success = np.exp(r @ np.log(eta))
    J = theta[:, None] * np.column_stack((a/w, c/b, -t))
    K = np.where(bell, 3/((1+3*theta)*(1-theta)), 1/(1-theta**2))
    F = J.T @ ((attempts * success * K)[:, None] * J)
    return (F + F.T)/2, dict(names=names, a=a, c=c, r=r, t=t,
                            theta=theta, s=success, J=J, K=K,
                            attempts=attempts)


def diagonal_crb(F):
    eigenvalues = np.linalg.eigvalsh(F)
    if eigenvalues[0] <= 0:
        raise ArithmeticError('FIM not positive definite')
    cond = eigenvalues[-1]/eigenvalues[0]
    if cond > 1e12:
        raise ArithmeticError(f'FIM is ill-conditioned (cond={cond:.3g})')
    return np.diag(np.linalg.solve(F, np.eye(len(F)))), cond


L = 4
W = np.full(4, .90)
B = np.array([.80, .90, .95])
ETA = np.full(4, .90) # Probability of generating one entangled pair
# within its allocated time-multiplexed window.
GAMMA_VALUES = (.02, .05, .10)
N_ATTEMPTS_PER_SETTING = 1000
DELTA_VALUES = np.geomspace(.05, 150., 300)


def gamma_crb_from_two_C1_observations(gamma, delta):
    """Marginal CRB(Gamma) with the other 2L-1 parameters freely estimated.

    Let I_i = N_i*s_i*theta_i^2*K_i denote information for log(theta_i).
    Because only C1 is observed twice (and the other independent probes
    each once), CRB(Gamma) = (1/I_1 + 1/I_2)/delta^2. The result must
    agree with the Gamma diagonal of the inverse full FIM.
    """
    _, info = expected_fim(L, W, B, gamma, ETA,
                           N_ATTEMPTS_PER_SETTING, delta_t=delta)
    i1, i2 = 0, 2*L-1

    def inverse_information(i):
        return 1/(info['attempts'][i]*info['s'][i]*
                  info['K'][i]*info['theta'][i]**2)

    return (inverse_information(i1)+inverse_information(i2))/delta**2


def main():
    names, _, c, _, _, _ = settings(L)
    print('Linear-probe node exponents (L1, L2, L3):')
    for i in range(L-1):
        print(f'  {names[L+i]}: {c[L+i].astype(int).tolist()}')

    fig, ax = plt.subplots(figsize=(7.3, 5.2))
    rows = []
    for gamma in GAMMA_VALUES:
        yy = np.array([gamma_crb_from_two_C1_observations(gamma, d)
                       for d in DELTA_VALUES])
        opt = minimize_scalar(
            lambda d: gamma_crb_from_two_C1_observations(gamma, d),
            bounds=(.05, 150.), method='bounded', options={'xatol':1e-9})
        F, info = expected_fim(L, W, B, gamma, ETA,
                               N_ATTEMPTS_PER_SETTING, delta_t=opt.x)
        crb, cond = diagonal_crb(F)
        if not np.isclose(crb[-1], opt.fun, rtol=1e-7):
            raise AssertionError((gamma, crb[-1], opt.fun))
        print(f'Gamma={gamma:.3f}: optimum DeltaT={opt.x:.5f}, '
              f'CRB(Gamma)={opt.fun:.6g}, full-FIM cond={cond:.3g}')
        ax.plot(DELTA_VALUES, yy, label=rf'$\Gamma={gamma:g}$', linewidth=3.5)
        ax.plot(opt.x, opt.fun, marker='o', markersize=10)
        rows.extend([[gamma, float(d), float(v)] for d, v in zip(DELTA_VALUES, yy)])
        rows.append([gamma, opt.x, opt.fun])

    ax.set_xlabel(r'Storage-time gap $\Delta T$ ($t_0$)',fontsize=20)
    ax.set_ylabel(r'$\mathrm{CRB}(\Gamma)$ ($t_0^{-2}$)',fontsize=20)
    ax.set_xscale('linear')
    ax.set_xlim(0, 120)
    ax.set_xticks(np.arange(0, 121, 20))
    ax.set_yscale('log')
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.tick_params(axis='both', which='minor', labelsize=20)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=20)
    ax.legend(
    fontsize=20,
    title=r'$\Gamma$ in $t_0^{-1}$',
    title_fontsize=17
)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(OUT/f'crb_gamma_vs_storage_gap.{ext}',
                    bbox_inches='tight', dpi=200)
    plt.close(fig)
    with (OUT/'storage_gap_data.csv').open('w', newline='') as fp:
        wr = csv.writer(fp)
        wr.writerow(['Gamma', 'DeltaT', 'CRB_Gamma'])
        wr.writerows(rows)
    print('Saved', OUT.resolve())


if __name__ == '__main__':
    main()

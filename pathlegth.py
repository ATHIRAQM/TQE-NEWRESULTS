from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'result_02_path_length'
OUT.mkdir(exist_ok=True, parents=True)

# Parameter order: [w_1,...,w_L, b_1,...,b_(L-1), Gamma].

def settings(L, delta_t=1.0):
    """Generate 2L settings: L cyclic, L-1 linear, and repeated C1.

    At L=4: C1=1, C2=1.2, C3=1.4, C4=1.1,
    L1=1.6, L2=1.8, L3=2.0, repeated C1=1+delta_t.

    Linear probe L_r has effective BSM-quality factor
        (product_{j=1}^{L-1} b_j) * b_r**2,
    with one additional locally prepared Werner pair at v_r.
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
        # Cyclic probes use each traversed link twice;
        # linear probes generate entanglement on each path link once.
        rr.append(a.copy() if bell else np.ones(L))
        ts.append(float(t))
        cyclic.append(bool(bell))

    for r in range(1, L):
        a = np.zeros(L)
        a[:r] = 2
        c = np.zeros(L-1)
        c[:r-1] = 2
        c[r-1] = 1
        add(f'C{r}', a, c, 1+0.2*(r-1), True)

    a = np.zeros(L)
    a[-1] = 2
    c = np.zeros(L-1)
    c[-1] = 1
    add(f'C{L}', a, c, 1.1, True)

    for r in range(1, L):
        a = np.ones(L)
        c = np.ones(L-1)
        c[r-1] = 3  # One BSM per node + second BSM and local Werner pair at v_r
        add(f'L{r}', a, c, 1.4+0.2*r, False)

    a = np.zeros(L)
    a[0] = 2
    c = np.zeros(L-1)
    c[0] = 1
    add('C1_repeated', a, c, 1+delta_t, True)
    return (names, np.vstack(aa), np.vstack(cc), np.vstack(rr),
            np.asarray(ts), np.asarray(cyclic))


def expected_fim(L, w, b, gamma, eta, attempts, delta_t=1.0):
    """Expected FIM of beta given heralded losses, excluding unknown eta block.

    attempts is either a scalar or vector of length 2L.
    """
    names, a, c, r, t, bell = settings(L, delta_t)
    w = np.broadcast_to(np.asarray(w, dtype=float), (L,))
    b = np.broadcast_to(np.asarray(b, dtype=float), (L-1,))
    eta = np.broadcast_to(np.asarray(eta, dtype=float), (L,))
    attempts = np.broadcast_to(np.asarray(attempts, dtype=float), (2*L,))
    if not (np.all((w > 0) & (w < 1)) and np.all((b > 0) & (b < 1))
            and np.all((eta > 0) & (eta <= 1)) and gamma >= 0
            and np.all(attempts > 0)):
        raise ValueError('Parameters outside allowed domains')
    theta = np.exp(a @ np.log(w) + c @ np.log(b) - gamma*t)
    s = np.exp(r @ np.log(eta))
    J = theta[:, None] * np.column_stack((a/w, c/b, -t))
    K = np.where(bell, 3/((1+3*theta)*(1-theta)), 1/(1-theta**2))
    F = J.T @ ((attempts*s*K)[:, None]*J)
    return (F+F.T)/2, dict(names=names, a=a, c=c, r=r, t=t,
                            theta=theta, s=s, J=J, K=K, attempts=attempts)


def diagonal_crb(F):
    eig = np.linalg.eigvalsh(F)
    if not eig[0] > 0:
        raise ArithmeticError('FIM not positive definite')
    cond = eig[-1]/eig[0]
    if cond > 1e12:
        raise ArithmeticError(f'FIM is ill-conditioned (cond={cond:.3g})')
    return np.diag(np.linalg.solve(F, np.eye(len(F)))), cond


# Baseline L=4 times match the manuscript simulations.
# Homogeneous w,b are intentional; the number of unknowns grows with L.
W_TRUE = 0.90
B_TRUE = 0.90
GAMMA_TRUE = 0.05
ETA_LEVELS = (1.00, 0.90)
N_ATTEMPTS_TOTAL = 8000  # Matches 8 x 1000 attempts at L=4
L_VALUES = range(2, 11)


def integer_budget(total, n):
    q, remainder = divmod(total, n)
    attempts = np.full(n, q, dtype=int)
    attempts[:remainder] += 1
    return attempts


def main():
    rows = []
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    link_lines, bsm_lines = [], []
    for eta in ETA_LEVELS:
        link, bsm = [], []
        for L in L_VALUES:
            n_settings = 2*L
            att = integer_budget(N_ATTEMPTS_TOTAL, n_settings)
            F, detail = expected_fim(L, W_TRUE, B_TRUE, GAMMA_TRUE, eta, att)
            d, cond = diagonal_crb(F)
            rank = np.linalg.matrix_rank(F)
            if rank != 2*L:
                raise RuntimeError(f'FIM rank {rank}/{2*L} at L={L}, eta={eta}')
            mw = float(d[:L].mean())
            mb = float(d[L:2*L-1].mean())
            link.append(mw)
            bsm.append(mb)
            rows.append([L, eta, len(att), int(att.sum()), int(att.min()),
                         int(att.max()), cond, mw, mb])
            print(f'L={L:2d} eta={eta:.2f} settings={2*L:2d} '
                  f'rank={rank}/{2*L} cond={cond:.3g} '
                  f'linkCRB={mw:.4g} bsmCRB={mb:.4g}')
        link_line, = ax.plot(list(L_VALUES), link, marker='o',
                             label=rf'$\eta={eta:g}$')
        bsm_line, = ax.plot(list(L_VALUES), bsm, marker='s', linestyle='--',
                            label=rf'$\eta={eta:g}$')
        link_lines.append(link_line)
        bsm_lines.append(bsm_line)

    ax.set_yscale('log')
    ax.set_xticks(list(L_VALUES))
    ax.set_xlabel('Path length, $L$ ', fontsize=20)
    ax.set_ylabel('Average parameter CRB', fontsize=20)
    ax.tick_params(labelsize=20)
    legend_links = ax.legend(handles=link_lines, loc='upper left',
                             title='Links', fontsize=20, title_fontsize=20,
                             ncol=1, frameon=True)
    ax.add_artist(legend_links)
    ax.legend(handles=bsm_lines, loc='lower right',
              title='BSMs', fontsize=20, title_fontsize=20,
              ncol=1, frameon=True)
    ax.grid(True, alpha=.25)
    fig.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(OUT/f'crb_vs_path_length.{ext}', bbox_inches='tight', dpi=200)
    plt.close(fig)
    with (OUT/'path_length_data.csv').open('w', newline='') as fp:
        wr = csv.writer(fp)
        wr.writerow(['L', 'eta', 'settings', 'attempts_total',
                     'attempts_per_setting_min', 'attempts_per_setting_max',
                     'FIM_condition_number', 'average_link_CRB', 'average_BSM_CRB'])
        wr.writerows(rows)
    print('Saved', OUT.resolve())


if __name__ == '__main__':
    main()

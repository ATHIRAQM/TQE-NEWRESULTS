from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt



# ---------------------------------------------------------------------

# SETTINGS

# ---------------------------------------------------------------------

L = 4

w = np.array([0.90, 0.90, 0.90, 0.90], dtype=float)

# Node-specific BSM qualities (not assumed equal during estimation).

b_base = np.array([0.80, 0.90, 0.95], dtype=float)

Gamma_base = 0.05

eta_base = np.array([0.90, 0.90, 0.90, 0.90], dtype=float)

N_ATTEMPTS = 1000  # attempted realizations PER probe-time setting



# Storage-time schedule: illustrative known effective (summed) memory times;

# replace with values from a concrete timing model before publication.

T_base = {'C1': 1.0, 'C2': 1.2, 'C3': 1.4, 'C4': 1.1,

          'L1': 1.6, 'L2': 1.8, 'L3': 2.0}

Delta_T = 1.0  # second realization of C1: T_C1 + Delta_T

OUTPUT_DIR = Path(__file__).resolve().parent / 'four_link_fim_results'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



# The exponent arrays use one imperfect locally prepared Bell pair at v_r
# for each L_r, modeled with the same quality b_r as the BSMs at v_r.

probes = {

    'C1': {'a': [2, 0, 0, 0], 'c': [1, 0, 0], 'measurement': 'BSM'},

    'C2': {'a': [2, 2, 0, 0], 'c': [2, 1, 0], 'measurement': 'BSM'},

    'C3': {'a': [2, 2, 2, 0], 'c': [2, 2, 1], 'measurement': 'BSM'},

    'C4': {'a': [0, 0, 0, 2], 'c': [0, 0, 1], 'measurement': 'BSM'},

    'L1': {'a': [1, 1, 1, 1], 'c': [3, 1, 1], 'measurement': 'Z'},

    'L2': {'a': [1, 1, 1, 1], 'c': [1, 3, 1], 'measurement': 'Z'},

    'L3': {'a': [1, 1, 1, 1], 'c': [1, 1, 3], 'measurement': 'Z'},

}

for p in probes.values():

    p['a'] = np.asarray(p['a'], dtype=float)

    p['c'] = np.asarray(p['c'], dtype=float)





def theta_probe(w, b, gamma, a, c, time):

    return float(np.prod(w**a) * np.prod(b**c) * np.exp(-gamma*time))





def probe_success_probability(name, eta):

    # Counts independent heralded link-generation successes for a probe.

    if name == 'C1':

        r = [2, 0, 0, 0]

    elif name == 'C2':

        r = [2, 2, 0, 0]

    elif name == 'C3':

        r = [2, 2, 2, 0]

    elif name == 'C4':

        r = [0, 0, 0, 2]

    elif name in ('L1', 'L2', 'L3'):

        r = [1, 1, 1, 1]

    else:

        raise ValueError(f'Unknown probe {name}')

    return float(np.prod(np.asarray(eta)**r))





def probe_fim(w, b, gamma, a, c, time, measurement):

    # FIM from ONE successfully obtained measurement, conditional on heralding.

    theta = theta_probe(w, b, gamma, a, c, time)

    if not 0.0 < theta < 1.0:

        raise ValueError(f'Effective Werner parameter outside (0,1): {theta}')

    gradient = theta * np.r_[a/w, c/b, -time]

    if measurement == 'BSM':

        scalar_fi = 3.0/((1.0+3.0*theta)*(1.0-theta))

    elif measurement == 'Z':

        scalar_fi = 1.0/(1.0-theta**2)

    else:

        raise ValueError(measurement)

    return scalar_fi*np.outer(gradient, gradient)





def total_fim(w, b, gamma, eta, delta_t=Delta_T, repeated=True):

    # Expected conditional-outcome information for FIXED N_ATTEMPTS/setting.

    fim = np.zeros((8,8), dtype=float)

    for name, p in probes.items():

        fim += (N_ATTEMPTS * probe_success_probability(name, eta)

                * probe_fim(w, b, gamma, p['a'], p['c'],

                            T_base[name], p['measurement']))

    if repeated:

        p = probes['C1']

        fim += (N_ATTEMPTS * probe_success_probability('C1', eta)

                * probe_fim(w, b, gamma, p['a'], p['c'],

                            T_base['C1']+delta_t, p['measurement']))

    return (fim + fim.T)/2.0





def crb_and_diagnostics(w, b, gamma, eta, delta_t=Delta_T, repeated=True):

    fim = total_fim(w, b, gamma, eta, delta_t, repeated)

    # Numerical rank based on relative singular-value tolerance (not a fixed

    # absolute 1e-10). Ill-conditioned cases are not interpreted as reliable.

    singular = np.linalg.svd(fim, compute_uv=False)

    rank = int(np.sum(singular > singular[0]*1e-11))

    cond = float(singular[0]/singular[-1]) if singular[-1] else np.inf

    if rank < 8 or not np.isfinite(cond) or cond > 1e11:

        return None, rank, cond

    # Solve rather than explicitly calling inv; symmetric matrix.

    covariance = np.linalg.solve(fim, np.eye(8))

    crb = np.diag(covariance)

    if np.any(crb <= 0):

        raise ArithmeticError('Nonpositive CRB from FIM')

    return crb, rank, cond





def evaluate_sweep(values, scenario, indices):

    output = np.full((len(indices), len(values)), np.nan)

    for n, v in enumerate(values):

        crb, _, _ = crb_and_diagnostics(*scenario(v))

        if crb is not None:

            output[:,n] = crb[indices]

    return output





FIGSIZE = (7.0, 5.0)

LABEL_SIZE = 20

TICK_SIZE = 20

LEGEND_SIZE = 20

LINE_WIDTH = 3.5

markers = ['o', 's', '^', 'D']





def figure_lines(x, ys, labels, xlabel, ylabel, filename, logy=True):

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for k, label in enumerate(labels):

        ax.plot(x, ys[k], linewidth=LINE_WIDTH, marker=markers[k % 4],

                markersize=5, markevery=max(1, len(x)//10), label=label)

    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)

    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)

    # Increase both major and minor tick label sizes

    ax.tick_params(axis='both', which='major', labelsize=20)

    ax.tick_params(axis='both', which='minor', labelsize=20)

    if logy:

        ax.set_yscale('log')

    ax.grid(True, alpha=0.3)

    ax.legend(fontsize=LEGEND_SIZE, frameon=True)

    fig.tight_layout()

    fig.savefig(OUTPUT_DIR / filename, bbox_inches='tight')

    plt.close(fig)





def main():

    # Explicit identifiability check for the eight-parameter joint model.

    base_crb, rank, cond = crb_and_diagnostics(w, b_base, Gamma_base, eta_base)

    no_repeat_crb, no_repeat_rank, _ = crb_and_diagnostics(

        w, b_base, Gamma_base, eta_base, repeated=False)

    print('Four-link parameters: (w1,w2,w3,w4,b1,b2,b3,Gamma)')

    print(f'Rank with seven original probes: {no_repeat_rank}/8')

    print(f'Rank with repeated C1 at distinct times: {rank}/8')

    print(f'FIM condition number (with repeat): {cond:.3g}')

    if base_crb is None or no_repeat_rank != 7:

        raise RuntimeError('Unexpected FIM identifiability at baseline.')

    print('Baseline CRBs: ', dict(zip(

        ['w1','w2','w3','w4','b1','b2','b3','Gamma'],

        np.round(base_crb, 8))))



    # FIGURE 1: different node-specific BSM qualities; only b1 varied.

    # b1 is kept below b2=0.90 and b3=0.95 throughout this sweep.

    b1_values = np.linspace(0.60, 0.96, 100)

    def with_b1(value, gamma=Gamma_base):

        b = b_base.copy()

        b[0] = value

        return w, b, gamma, eta_base

    crb_links_b = evaluate_sweep(b1_values, with_b1, np.arange(4))

    figure_lines(b1_values, crb_links_b,

                 [rf'$w_{i}$' for i in range(1,5)],

                 r'BSM parameter $b_1$', r'$\mathrm{CRB}(w_k)$',

                 'CRB_links_vs_b1.pdf')



    # FIGURE 2: combined BSM and memory decoherence, focusing on w1.

    gamma_levels = [0.01, 0.05, 0.10, 0.15]

    crb_combined = np.vstack([

        evaluate_sweep(b1_values, lambda val, g=g: with_b1(val,g), [0])[0]

        for g in gamma_levels])

    figure_lines(b1_values, crb_combined,

                 [rf'$\Gamma={g:.2f}$' for g in gamma_levels],

                 r'BSM parameter $b_1$', r'$\mathrm{CRB}(w_1)$',

                 'CRB_w1_vs_BSM_multiple_Gamma.pdf')



    # FIGURE 3: retain the separate Gamma sensitivity (all four links).

    gamma_values = np.linspace(0.01, 0.20, 100)

    crb_links_gamma = evaluate_sweep(

        gamma_values, lambda gamma: (w, b_base, gamma, eta_base),

        np.arange(4))

    figure_lines(gamma_values, crb_links_gamma,

                 [rf'$w_{i}$' for i in range(1,5)],

                 r'Memory-decoherence rate $\Gamma$', r'$\mathrm{CRB}(w_k)$',

                 'CRB_links_vs_Gamma.pdf')



    # FIGURE 4: heralded loss, uniform transmissivity SCENARIO; each eta_k

    # is still an individual parameter of the loss model (not estimated here).

    eta_values = np.linspace(0.60, 1.00, 100)

    crb_links_eta = evaluate_sweep(

        eta_values,

        lambda eta: (w, b_base, Gamma_base, np.full(L, eta)),

        np.arange(4))

    figure_lines(eta_values, crb_links_eta,

                 [rf'$w_{i}$' for i in range(1,5)],

                 r'Link generation success probability $\eta$', r'$\mathrm{CRB}(w_k)$',

                 'CRB_links_vs_loss.pdf')



    # FIGURE 5: storage-time separation. Identical C1 configuration, T2 != T1.

    # At Delta_T=0, no additional independent direction for Gamma; avoid it.

    delta_values = np.linspace(0.05, 3.00, 100)

    crb_time = np.full((2,len(delta_values)), np.nan)

    for i, delta in enumerate(delta_values):

        crb, _, _ = crb_and_diagnostics(

            w, b_base, Gamma_base, eta_base, delta_t=delta)

        if crb is not None:

            crb_time[:,i] = crb[[0,7]]

    figure_lines(delta_values, crb_time,

                 [r'$w_1$', r'$\Gamma$'],

                 r'Storage-time separation $\Delta T$',

                 r'$\mathrm{CRB}$', 'CRB_vs_storage_time_separation.pdf')



    print(f'Saved five PDF figures to {OUTPUT_DIR.resolve()}')





if __name__ == '__main__':

    main()
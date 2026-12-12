from pathlib import Path

import argparse

import csv



import numpy as np

from scipy.optimize import minimize



import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt





# ============================================================

# SETTINGS

# ============================================================



SEED = 12345



DEFAULT_N_VALUES = [

    50, 100, 200, 500,

    1000, 2000, 5000, 10000, 100000

]



DEFAULT_TRIALS = 2000



# True parameters:

# w1,w2,w3,w4,b1,b2,b3,Gamma



BETA_TRUE = np.array([

    0.90, 0.90, 0.90, 0.90,

    0.80, 0.90, 0.95,

    0.05

], dtype=float)



# Known link transmissivities

ETA = np.array([

    0.90, 0.90, 0.90, 0.90

], dtype=float)



PARAM_NAMES = [

    r"$w_1$", r"$w_2$", r"$w_3$", r"$w_4$",

    r"$b_1$", r"$b_2$", r"$b_3$", r"$\Gamma$"

]



PROBE_NAMES = [

    "C1(T1)", "C1(T2)", "C2", "C3",

    "C4", "L1", "L2", "L3"

]



# Known, illustrative effective storage times

TIMES = np.array([

    1.0, 2.0, 1.2, 1.4,

    1.1, 1.6, 1.8, 2.0

], dtype=float)



# ------------------------------------------------------------

# Probe exponents

# Columns: w1,w2,w3,w4,b1,b2,b3

# ------------------------------------------------------------



EXPONENTS = np.array([

    [2, 0, 0, 0, 1, 0, 0],  # C1(T1)

    [2, 0, 0, 0, 1, 0, 0],  # C1(T2)

    [2, 2, 0, 0, 2, 1, 0],  # C2

    [2, 2, 2, 0, 2, 2, 1],  # C3

    [0, 0, 0, 2, 0, 0, 1],  # C4

    [1, 1, 1, 1, 3, 1, 1],  # L1: w1*w2*w3*w4*b1^3*b2*b3

    [1, 1, 1, 1, 1, 3, 1],  # L2: w1*w2*w3*w4*b1*b2^3*b3

    [1, 1, 1, 1, 1, 1, 3],  # L3: w1*w2*w3*w4*b1*b2*b3^3

], dtype=float)



# Heralded generation exponents

SUCCESS_EXPONENTS = np.array([

    [2, 0, 0, 0],

    [2, 0, 0, 0],

    [2, 2, 0, 0],

    [2, 2, 2, 0],

    [0, 0, 0, 2],

    [1, 1, 1, 1],

    [1, 1, 1, 1],

    [1, 1, 1, 1]

], dtype=float)



SUCCESS_PROBS = np.prod(

    ETA[None, :] ** SUCCESS_EXPONENTS,

    axis=1

)



# Physical region:

# 0 < wk < 1

# 0 < bj < 1

# Gamma > 0



BOUND_EPS = 1e-5



PARAM_BOUNDS = (

    [(BOUND_EPS, 1.0 - BOUND_EPS)] * 7

    + [(BOUND_EPS, None)]

)



OUTPUT_DIR = (

    Path(__file__).resolve().parent

    / "four_link_monte_carlo_results"

)





# ============================================================

# EFFECTIVE PROBE PARAMETERS AND JACOBIAN

# ============================================================



def theta_and_jacobian(beta):



    alpha = np.asarray(beta[:7], dtype=float)

    gamma = float(beta[7])



    # theta_p = product(alpha_j^exponent) exp(-Gamma*T_p)

    theta = np.exp(

        EXPONENTS @ np.log(alpha)

        - gamma * TIMES

    )



    # Derivatives with respect to the 8 parameters

    J = theta[:, None] * np.column_stack((

        EXPONENTS / alpha,

        -TIMES

    ))



    return theta, J





# ============================================================

# SIMULATE HERALDED MEASUREMENT OUTCOMES

# ============================================================



def simulate_counts(beta, n_attempts, rng):



    theta, _ = theta_and_jacobian(beta)



    # Successful probe-generation counts

    n_success = rng.binomial(

        n_attempts,

        SUCCESS_PROBS

    )



    # First five settings are cyclic (Bell measurement)

    # Last three settings are linear (Z measurement)



    p_positive = np.r_[

        (1.0 + 3.0 * theta[:5]) / 4.0,

        (1.0 + theta[5:]) / 2.0

    ]



    n_positive = np.empty(8, dtype=int)



    for i in range(8):

        n_positive[i] = rng.binomial(

            n_success[i],

            p_positive[i]

        )



    return n_success, n_positive





# ============================================================

# JOINT NEGATIVE LOG-LIKELIHOOD AND GRADIENT

# ============================================================



def nll_and_gradient(beta, n_success, n_positive):



    theta, J = theta_and_jacobian(beta)



    p = np.r_[

        (1.0 + 3.0 * theta[:5]) / 4.0,

        (1.0 + theta[5:]) / 2.0

    ]



    p = np.clip(p, 1e-14, 1.0 - 1e-14)



    n_negative = n_success - n_positive



    log_likelihood = np.sum(

        n_positive * np.log(p)

        + n_negative * np.log1p(-p)

    )



    dldp = (

        n_positive / p

        - n_negative / (1.0 - p)

    )



    dpdtheta = np.r_[

        np.full(5, 0.75),

        np.full(3, 0.5)

    ]



    gradient = -(dldp * dpdtheta) @ J



    return -log_likelihood, gradient





# ============================================================

# JOINT MLE

# ============================================================



INITIAL_GUESSES = [

    np.array([

        0.83, 0.83, 0.83, 0.83,

        0.83, 0.83, 0.83, 0.08

    ]),

    np.array([

        0.70, 0.85, 0.80, 0.90,

        0.75, 0.85, 0.90, 0.12

    ]),

    np.array([

        0.95, 0.75, 0.95, 0.75,

        0.90, 0.75, 0.90, 0.02

    ])

]





def estimate_joint_mle(n_success, n_positive):



    scale = max(float(np.sum(n_success)), 1.0)



    def objective(beta):



        value, gradient = nll_and_gradient(

            beta,

            n_success,

            n_positive

        )



        return value / scale, gradient / scale



    failures = []



    for x0 in INITIAL_GUESSES:



        result = minimize(

            objective,

            x0,

            method="L-BFGS-B",

            jac=True,

            bounds=PARAM_BOUNDS,

            options={

                "maxiter": 1500,

                "maxls": 50,

                "ftol": 1e-13,

                "gtol": 1e-9

            }

        )



        if (

            result.success

            and np.all(np.isfinite(result.x))

            and np.isfinite(result.fun)

        ):

            return np.asarray(result.x), result.fun * scale



        failures.append(str(result.message))



    raise RuntimeError(

        "Joint MLE failed to converge: "

        + "; ".join(failures)

    )





# ============================================================

# FISHER INFORMATION MATRIX

# ============================================================



def total_fim(beta, n_attempts):



    theta, J = theta_and_jacobian(beta)



    # Cyclic measurement Fisher-information coefficient

    K_cyclic = 3.0 / (

        (1.0 + 3.0 * theta[:5])

        * (1.0 - theta[:5])

    )



    # Linear measurement Fisher-information coefficient

    K_linear = 1.0 / (

        1.0 - theta[5:] ** 2

    )



    K = np.r_[K_cyclic, K_linear]



    # Expected successful measurements

    weights = (

        n_attempts

        * SUCCESS_PROBS

        * K

    )



    F = J.T @ (weights[:, None] * J)



    return (F + F.T) / 2.0





# ============================================================

# CRAMER-RAO BOUND

# ============================================================



def crb(beta, n_attempts):



    F = total_fim(beta, n_attempts)



    singular_values = np.linalg.svd(

        F,

        compute_uv=False

    )



    rank = int(np.sum(

        singular_values

        > singular_values[0] * 1e-11

    ))



    if rank != 8:

        raise ValueError(

            f"FIM rank is {rank}/8"

        )



    covariance = np.linalg.solve(

        F,

        np.eye(8)

    )



    return np.diag(covariance)





# ============================================================

# FIGURE SETTINGS

# ============================================================



FIGSIZE = (7.0, 5.0)



LABEL_SIZE = 18

TICK_SIZE = 16

LEGEND_SIZE = 13



LINE_WIDTH = 2.2

MARKER_SIZE = 7



MARKERS = ["o", "s", "^", "D"]





def plot_parameter_group(

    ax,

    n_values,

    mse,

    crb_values,

    indices,

    legend_size=LEGEND_SIZE

):



    for j, idx in enumerate(indices):



        # MLE MSE

        line, = ax.loglog(

            n_values,

            mse[:, idx],

            marker=MARKERS[j % 4],

            markersize=MARKER_SIZE,

            linewidth=LINE_WIDTH,

            label=PARAM_NAMES[idx] + " MLE"

        )



        # CRB with the same color

        ax.loglog(

            n_values,

            crb_values[:, idx],

            color=line.get_color(),

            linestyle="--",

            linewidth=LINE_WIDTH,

            label=PARAM_NAMES[idx] + " CRB"

        )



    ax.set_ylabel(

        "MSE and CRB",

        fontsize=LABEL_SIZE

    )



    ax.tick_params(

        axis="both",

        which="major",

        labelsize=TICK_SIZE

    )



    ax.tick_params(

        axis="both",

        which="minor",

        labelsize=TICK_SIZE

    )



    ax.grid(

        True,

        which="major",

        alpha=0.3

    )



    ax.legend(

        fontsize=legend_size,

        ncol=2 if len(indices) > 1 else 1,

        frameon=True

    )





# ============================================================

# FIGURE 1: FOUR LINK PARAMETERS

# ============================================================



def figure_links(n_values, mse, crb_values):



    fig, ax = plt.subplots(figsize=FIGSIZE)



    plot_parameter_group(

        ax,

        n_values,

        mse,

        crb_values,

        indices=[0, 1, 2, 3],

        legend_size=13

    )



    ax.set_xlabel(

        "Number of probe attempts per setting, $N$",

        fontsize=LABEL_SIZE

    )



    fig.tight_layout()



    fig.savefig(

        OUTPUT_DIR / "mle_crb_links_gamma_L4.pdf",

        bbox_inches="tight"

    )



    plt.close(fig)







# ============================================================

# FIGURE 2: BSM AND DECOHERENCE PARAMETERS

# ALL FOUR PARAMETERS ON THE SAME AXES

# ============================================================



def figure_bsm_decoherence(n_values, mse, crb_values):



    fig, ax = plt.subplots(figsize=FIGSIZE)



    # b1, b2, b3, Gamma

    indices = [4, 5, 6, 7]



    markers = ["o", "s", "^", "D"]



    for j, idx in enumerate(indices):



        # Monte Carlo MSE

        line, = ax.loglog(

            n_values,

            mse[:, idx],

            marker=markers[j],

            markersize=MARKER_SIZE,

            linewidth=LINE_WIDTH,

            label=PARAM_NAMES[idx] + " MLE"

        )



        # Corresponding theoretical CRB

        ax.loglog(

            n_values,

            crb_values[:, idx],

            color=line.get_color(),

            linestyle="--",

            linewidth=LINE_WIDTH,

            label=PARAM_NAMES[idx] + " CRB"

        )



    ax.set_xlabel(

        "Number of probe attempts per setting, $N$",

        fontsize=LABEL_SIZE

    )



    ax.set_ylabel(

        "MSE and CRB",

        fontsize=LABEL_SIZE

    )



    ax.tick_params(

        axis="both",

        which="major",

        labelsize=TICK_SIZE

    )



    ax.tick_params(

        axis="both",

        which="minor",

        labelsize=TICK_SIZE

    )



    ax.grid(True, which="major", alpha=0.3)



    ax.legend(

        fontsize=LEGEND_SIZE,

        ncol=2,

        frameon=True

    )



    fig.tight_layout()



    fig.savefig(

        OUTPUT_DIR / "mle_crb_bsm_decoherence_L4.pdf",

        bbox_inches="tight"

    )



    plt.close(fig)





# ============================================================

# MONTE CARLO

# ============================================================



def main():



    parser = argparse.ArgumentParser()



    parser.add_argument(

        "--trials",

        type=int,

        default=DEFAULT_TRIALS

    )



    parser.add_argument(

        "--n-values",

        type=int,

        nargs="+",

        default=DEFAULT_N_VALUES

    )



    args = parser.parse_args()



    if args.trials < 2:

        parser.error("At least two Monte Carlo trials required.")



    if any(n < 1 for n in args.n_values):

        parser.error("All attempt counts must be positive.")



    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )



    rng = np.random.default_rng(SEED)



    n_values = np.asarray(

        args.n_values,

        dtype=int

    )



    mse = np.zeros((len(n_values), 8))

    bias = np.zeros_like(mse)

    variance = np.zeros_like(mse)

    crb_values = np.zeros_like(mse)

    mse_se = np.zeros_like(mse)



    # --------------------------------------------------------

    # Identifiability check

    # --------------------------------------------------------



    theta, J = theta_and_jacobian(BETA_TRUE)



    F = total_fim(BETA_TRUE, 1000)



    print("\nFour-link joint estimation model")

    print("True parameters:", BETA_TRUE)

    print("Heralded transmissivities:", ETA)

    print("Storage times:", TIMES)



    print(

        "Jacobian rank:",

        np.linalg.matrix_rank(J),

        "/8"

    )



    print(

        "FIM rank:",

        np.linalg.matrix_rank(F),

        "/8"

    )



    print(

        "FIM condition number:",

        np.linalg.cond(F)

    )



    if (

        np.linalg.matrix_rank(J) != 8

        or np.linalg.matrix_rank(F) != 8

    ):

        raise RuntimeError(

            "Eight-parameter model is not locally identifiable."

        )



    # --------------------------------------------------------

    # Monte Carlo estimation

    # --------------------------------------------------------



    for n_idx, N in enumerate(n_values):



        print(f"\nRunning N = {N}")



        estimates = np.empty(

            (args.trials, 8)

        )



        for r in range(args.trials):



            n_success, n_positive = simulate_counts(

                BETA_TRUE,

                int(N),

                rng

            )



            try:

                estimate, _ = estimate_joint_mle(

                    n_success,

                    n_positive

                )

            except RuntimeError as exc:

                raise RuntimeError(

                    f"MLE failed at N={N}, trial={r+1}"

                ) from exc



            estimates[r, :] = estimate



        # ----------------------------------------------------

        # Estimation statistics

        # ----------------------------------------------------



        errors = estimates - BETA_TRUE



        squared_errors = errors ** 2



        mean_estimate = estimates.mean(axis=0)



        bias[n_idx, :] = (

            mean_estimate - BETA_TRUE

        )



        variance[n_idx, :] = np.mean(

            (estimates - mean_estimate) ** 2,

            axis=0

        )



        mse[n_idx, :] = np.mean(

            squared_errors,

            axis=0

        )



        mse_se[n_idx, :] = (

            squared_errors.std(axis=0, ddof=1)

            / np.sqrt(args.trials)

        )



        crb_values[n_idx, :] = crb(

            BETA_TRUE,

            int(N)

        )



        # Verify MSE = variance + bias^2

        error = np.max(np.abs(

            mse[n_idx, :]

            - variance[n_idx, :]

            - bias[n_idx, :] ** 2

        ))



        if error > 1e-9:

            raise AssertionError(

                f"MSE decomposition error: {error}"

            )



        print(

            f"MSE/CRB(w1) = "

            f"{mse[n_idx,0] / crb_values[n_idx,0]:.4f}"

        )



        print(

            f"MSE/CRB(Gamma) = "

            f"{mse[n_idx,7] / crb_values[n_idx,7]:.4f}"

        )



    # ========================================================

    # SAVE NUMERICAL RESULTS

    # ========================================================



    csv_path = (

        OUTPUT_DIR / "monte_carlo_summary.csv"

    )



    with csv_path.open("w", newline="") as file:



        writer = csv.writer(file)



        writer.writerow([

            "N_attempts_per_probe_setting",

            "parameter",

            "true",

            "bias",

            "variance",

            "MSE",

            "MSE_MC_standard_error",

            "CRB",

            "MSE_over_CRB"

        ])



        names = [

            "w1", "w2", "w3", "w4",

            "b1", "b2", "b3", "Gamma"

        ]



        for n_idx, N in enumerate(n_values):



            for k, name in enumerate(names):



                writer.writerow([

                    N,

                    name,

                    BETA_TRUE[k],

                    bias[n_idx, k],

                    variance[n_idx, k],

                    mse[n_idx, k],

                    mse_se[n_idx, k],

                    crb_values[n_idx, k],

                    mse[n_idx, k] / crb_values[n_idx, k]

                ])



    # ========================================================

    # GENERATE ONLY TWO FIGURES

    # ========================================================



    figure_links(

        n_values,

        mse,

        crb_values

    )



    figure_bsm_decoherence(

        n_values,

        mse,

        crb_values

    )



    print("\nResults saved to:", OUTPUT_DIR.resolve())



    print("\nGenerated figures:")

    print("1. mle_crb_links_gamma_L4.pdf")

    print("2. mle_crb_bsm_decoherence_L4.pdf")





if __name__ == "__main__":

    main()


# from pathlib import Path
# import argparse
# import csv
# import numpy as np
# from scipy.optimize import minimize
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# # ============================================================
# # SETTINGS
# # ============================================================
# SEED = 12345
# DEFAULT_N_VALUES = [
#     50, 100, 200, 500,
#     1000, 2000, 5000, 10000, 100000
# ]
# DEFAULT_TRIALS = 2000
# # True parameters:
# # w1,w2,w3,w4,b1,b2,b3,Gamma
# BETA_TRUE = np.array([
#     0.90, 0.90, 0.90, 0.90,
#     0.80, 0.90, 0.95,
#     0.05
# ], dtype=float)
# # Known window-level link generation success probabilities
# ETA = np.array([
#     0.90, 0.90, 0.90, 0.90
# ], dtype=float)
# PARAM_NAMES = [
#     r"$w_1$", r"$w_2$", r"$w_3$", r"$w_4$",
#     r"$b_1$", r"$b_2$", r"$b_3$", r"$\Gamma$"
# ]
# PROBE_NAMES = [
#     "C1(T1)", "C1(T2)", "C2", "C3",
#     "C4", "L1", "L2", "L3"
# ]
# # Known, illustrative effective storage times
# TIMES = np.array([
#     1.0, 2.0, 1.2, 1.4,
#     1.1, 1.6, 1.8, 2.0
# ], dtype=float)
# # ------------------------------------------------------------
# # Probe exponents
# # Columns: w1,w2,w3,w4,b1,b2,b3
# # ------------------------------------------------------------
# EXPONENTS = np.array([
#     [2, 0, 0, 0, 1, 0, 0],  # C1(T1)
#     [2, 0, 0, 0, 1, 0, 0],  # C1(T2)
#     [2, 2, 0, 0, 2, 1, 0],  # C2
#     [2, 2, 2, 0, 2, 2, 1],  # C3
#     [0, 0, 0, 2, 0, 0, 1],  # C4
#     [1, 1, 1, 1, 3, 1, 1],  # L1: w1*w2*w3*w4*b1^3*b2*b3
#     [1, 1, 1, 1, 1, 3, 1],  # L2: w1*w2*w3*w4*b1*b2^3*b3
#     [1, 1, 1, 1, 1, 1, 3],  # L3: w1*w2*w3*w4*b1*b2*b3^3
# ], dtype=float)
# # Heralded generation exponents
# SUCCESS_EXPONENTS = np.array([
#     [2, 0, 0, 0],
#     [2, 0, 0, 0],
#     [2, 2, 0, 0],
#     [2, 2, 2, 0],
#     [0, 0, 0, 2],
#     [1, 1, 1, 1],
#     [1, 1, 1, 1],
#     [1, 1, 1, 1]
# ], dtype=float)
# SUCCESS_PROBS = np.prod(
#     ETA[None, :] ** SUCCESS_EXPONENTS,
#     axis=1
# )
# # Physical region:
# # 0 < wk < 1
# # 0 < bj < 1
# # Gamma >= 0
# BOUND_EPS = 1e-5
# PARAM_BOUNDS = (
#     [(BOUND_EPS, 1.0 - BOUND_EPS)] * 7
#     + [(0.0, None)]
# )
# OUTPUT_DIR = (
#     Path(__file__).resolve().parent
#     / "four_link_monte_carlo_two_legends_results"
# )
# # ============================================================
# # EFFECTIVE PROBE PARAMETERS AND JACOBIAN
# # ============================================================
# def theta_and_jacobian(beta):
#     alpha = np.asarray(beta[:7], dtype=float)
#     gamma = float(beta[7])
#     # theta_p = product(alpha_j^exponent) exp(-Gamma*T_p)
#     theta = np.exp(
#         EXPONENTS @ np.log(alpha)
#         - gamma * TIMES
#     )
#     # Derivatives with respect to the 8 parameters
#     J = theta[:, None] * np.column_stack((
#         EXPONENTS / alpha,
#         -TIMES
#     ))
#     return theta, J
# # ============================================================
# # SIMULATE HERALDED MEASUREMENT OUTCOMES
# # ============================================================
# def simulate_counts(beta, n_attempts, rng):
#     theta, _ = theta_and_jacobian(beta)
#     # Successful probe-generation counts
#     n_success = rng.binomial(
#         n_attempts,
#         SUCCESS_PROBS
#     )
#     # First five settings are cyclic (Bell measurement)
#     # Last three settings are linear (Z measurement)
#     p_positive = np.r_[
#         (1.0 + 3.0 * theta[:5]) / 4.0,
#         (1.0 + theta[5:]) / 2.0
#     ]
#     n_positive = np.empty(8, dtype=int)
#     for i in range(8):
#         n_positive[i] = rng.binomial(
#             n_success[i],
#             p_positive[i]
#         )
#     return n_success, n_positive
# # ============================================================
# # JOINT NEGATIVE LOG-LIKELIHOOD AND GRADIENT
# # ============================================================
# def nll_and_gradient(beta, n_success, n_positive):
#     theta, J = theta_and_jacobian(beta)
#     p = np.r_[
#         (1.0 + 3.0 * theta[:5]) / 4.0,
#         (1.0 + theta[5:]) / 2.0
#     ]
#     p = np.clip(p, 1e-14, 1.0 - 1e-14)
#     n_negative = n_success - n_positive
#     log_likelihood = np.sum(
#         n_positive * np.log(p)
#         + n_negative * np.log1p(-p)
#     )
#     dldp = (
#         n_positive / p
#         - n_negative / (1.0 - p)
#     )
#     dpdtheta = np.r_[
#         np.full(5, 0.75),
#         np.full(3, 0.5)
#     ]
#     gradient = -(dldp * dpdtheta) @ J
#     return -log_likelihood, gradient
# # ============================================================
# # JOINT MLE
# # ============================================================
# INITIAL_GUESSES = [
#     np.array([
#         0.83, 0.83, 0.83, 0.83,
#         0.83, 0.83, 0.83, 0.08
#     ]),
#     np.array([
#         0.70, 0.85, 0.80, 0.90,
#         0.75, 0.85, 0.90, 0.12
#     ]),
#     np.array([
#         0.95, 0.75, 0.95, 0.75,
#         0.90, 0.75, 0.90, 0.02
#     ])
# ]
# def closed_form_mle(n_success, n_positive):
#     """Appendix A: return an admissible closed-form MLE or None.

#     Settings: C1(T1), C1(T2), C2, C3, C4, L1, L2, L3.
#     No clipping of probe estimates or recovered physical parameters.
#     The same numerical parameter bounds are used in both branches.
#     """
#     if np.any(n_success <= 0):
#         return None

#     # Eqs. (59), (61): unconstrained probe-level MLEs.
#     theta_hat = np.empty(8)
#     theta_hat[:5] = (4.0*n_positive[:5] - n_success[:5]) / (3.0*n_success[:5])
#     theta_hat[5:] = (2.0*n_positive[5:] - n_success[5:]) / n_success[5:]
#     if not np.all(np.isfinite(theta_hat) & (theta_hat > 0) & (theta_hat < 1)):
#         return None

#     # Eq. (109): common effective memory-pair decoherence rate.
#     log_theta = np.log(theta_hat)
#     gamma_hat = (log_theta[0] - log_theta[1]) / (TIMES[1] - TIMES[0])
#     if not np.isfinite(gamma_hat) or gamma_hat < 0:
#         return None

#     # Eq. (110): log of decoherence-corrected probe estimates.
#     log_f = log_theta + gamma_hat * TIMES
#     c1, c2, c3, c4 = log_f[[0, 2, 3, 4]]
#     ell = log_f[5:]

#     # Eq. (111): BSM parameter recovery for the cubic probe model.
#     y1, y2, y3 = 0.5 * (ell - 0.5*(c3 + c4))

#     # Eqs. (112)–(114): link parameter recovery.
#     x1 = 0.5*(c1 - y1)
#     x2 = 0.5*(c2 - c1 - y1 - y2)
#     x3 = 0.5*(c3 - c2 - y2 - y3)
#     x4 = 0.5*(c4 - y3)

#     # Eq. (115): recover the physical parameters by exponentiation.
#     with np.errstate(over="ignore", under="ignore"):
#         alpha_hat = np.exp([x1, x2, x3, x4, y1, y2, y3])
#     beta_hat = np.r_[alpha_hat, gamma_hat]
#     if not np.all(np.isfinite(beta_hat)):
#         return None
#     if np.any(alpha_hat < BOUND_EPS) or np.any(alpha_hat > 1.0 - BOUND_EPS):
#         return None

#     # Verify that all eight probe estimates are jointly reproduced.
#     fitted_theta, _ = theta_and_jacobian(beta_hat)
#     if not np.allclose(fitted_theta, theta_hat, rtol=1e-10, atol=1e-12):
#         return None
#     return beta_hat


# def estimate_joint_mle(n_success, n_positive):
#     """Use closed-form MLE first, otherwise constrained joint MLE."""
#     beta_hat = closed_form_mle(n_success, n_positive)
#     if beta_hat is not None:
#         value, _ = nll_and_gradient(beta_hat, n_success, n_positive)
#         return beta_hat, value, "closed_form"

#     # Fallback: maximize Eq. (65) subject to numerical bounds.
#     # Optimize log(w), log(b), Gamma instead of w,b,Gamma directly.
#     # This preserves the likelihood and bounds. Compare all
#     # converged starts; global optimality is not guaranteed by L-BFGS-B.
#     scale = max(float(np.sum(n_success)), 1.0)
#     log_bounds = [(np.log(BOUND_EPS), np.log1p(-BOUND_EPS))]*7 + [(0.0, None)]

#     def objective(z):
#         beta = np.r_[np.exp(z[:7]), z[7]]
#         value, gradient = nll_and_gradient(beta, n_success, n_positive)
#         gradient = gradient * np.r_[beta[:7], 1.0]
#         return value / scale, gradient / scale

#     candidates = []
#     failures = []
#     for x0 in INITIAL_GUESSES:
#         z0 = np.r_[np.log(x0[:7]), x0[7]]
#         result = minimize(
#             objective, z0, method="L-BFGS-B", jac=True,
#             bounds=log_bounds,
#             options={"maxiter": 1500, "maxls": 50,
#                      "ftol": 1e-13, "gtol": 1e-9}
#         )
#         if result.success and np.all(np.isfinite(result.x)) and np.isfinite(result.fun):
#             candidates.append(result)
#         else:
#             failures.append(str(result.message))
#     if not candidates:
#         raise RuntimeError("Joint MLE failed to converge: " + "; ".join(failures))
#     best = min(candidates, key=lambda result: result.fun)
#     beta_hat = np.r_[np.exp(best.x[:7]), best.x[7]]
#     return beta_hat, best.fun * scale, "numerical"

# # ============================================================
# # FISHER INFORMATION MATRIX
# # ============================================================
# def total_fim(beta, n_attempts):
#     theta, J = theta_and_jacobian(beta)
#     # Cyclic measurement Fisher-information coefficient
#     K_cyclic = 3.0 / (
#         (1.0 + 3.0 * theta[:5])
#         * (1.0 - theta[:5])
#     )
#     # Linear measurement Fisher-information coefficient
#     K_linear = 1.0 / (
#         1.0 - theta[5:] ** 2
#     )
#     K = np.r_[K_cyclic, K_linear]
#     # Expected successful measurements
#     weights = (
#         n_attempts
#         * SUCCESS_PROBS
#         * K
#     )
#     F = J.T @ (weights[:, None] * J)
#     return (F + F.T) / 2.0
# # ============================================================
# # CRAMER-RAO BOUND
# # ============================================================
# def crb(beta, n_attempts):
#     F = total_fim(beta, n_attempts)
#     singular_values = np.linalg.svd(
#         F,
#         compute_uv=False
#     )
#     rank = int(np.sum(
#         singular_values
#         > singular_values[0] * 1e-11
#     ))
#     if rank != 8:
#         raise ValueError(
#             f"FIM rank is {rank}/8"
#         )
#     covariance = np.linalg.solve(
#         F,
#         np.eye(8)
#     )
#     return np.diag(covariance)
# # ============================================================
# # FIGURE SETTINGS
# # ============================================================
# FIGSIZE = (7.0, 5.0)
# LABEL_SIZE = 20
# TICK_SIZE = 20
# LEGEND_SIZE = 20
# LINE_WIDTH = 2.2
# MARKER_SIZE = 7
# MARKERS = ["o", "s", "^", "D"]
# def plot_parameter_group(
#     ax, n_values, mse, crb_values, indices,
#     legend_size=LEGEND_SIZE
# ):
#     mse_handles = []
#     crb_handles = []
#     for j, idx in enumerate(indices):
#         # Empirical MSE of the MLE (not the estimate itself).
#         line_mse, = ax.loglog(
#             n_values, mse[:, idx],
#             marker=MARKERS[j % len(MARKERS)],
#             markersize=MARKER_SIZE,
#             linewidth=LINE_WIDTH,
#             linestyle="-",
#             label=PARAM_NAMES[idx]
#         )
#         mse_handles.append(line_mse)
#         # Theoretical CRB, with matching parameter colour.
#         line_crb, = ax.loglog(
#             n_values, crb_values[:, idx],
#             color=line_mse.get_color(),
#             linestyle="--",
#             linewidth=LINE_WIDTH,
#             label=PARAM_NAMES[idx]
#         )
#         crb_handles.append(line_crb)
#     ax.set_ylabel("MSE and CRB", fontsize=LABEL_SIZE)
#     ax.tick_params(axis="both", which="both", labelsize=TICK_SIZE)
#     ax.grid(True, which="major", alpha=0.3)

#     # Keep both legends on the same axes.
#     legend_mse = ax.legend(
#         handles=mse_handles, title="MSEs", loc="lower left",
#         fontsize=legend_size, title_fontsize=legend_size,
#         ncol=2, frameon=True, framealpha=1.0,
#         columnspacing=0.7, handlelength=1.6,
#         handletextpad=0.4, borderpad=0.4
#     )
#     ax.add_artist(legend_mse)
#     ax.legend(
#         handles=crb_handles, title="CRBs", loc="upper right",
#         fontsize=legend_size, title_fontsize=legend_size,
#         ncol=2, frameon=True, framealpha=1.0,
#         columnspacing=0.7, handlelength=1.6,
#         handletextpad=0.4, borderpad=0.4
#     )

# # ============================================================
# # FIGURE 1: FOUR LINK PARAMETERS
# # ============================================================
# def figure_links(n_values, mse, crb_values):
#     fig, ax = plt.subplots(figsize=FIGSIZE)
#     plot_parameter_group(
#         ax,
#         n_values,
#         mse,
#         crb_values,
#         indices=[0, 1, 2, 3],
#         legend_size=LEGEND_SIZE
#     )
#     ax.set_xlabel(
#         "Number of probe attempts per setting, $N$",
#         fontsize=LABEL_SIZE
#     )
#     fig.tight_layout()
#     fig.savefig(
#         OUTPUT_DIR / "mle_crb_links_gamma_L4.pdf",
#         bbox_inches="tight"
#     )
#     plt.close(fig)
# # ============================================================
# # FIGURE 2: BSM AND DECOHERENCE PARAMETERS
# # ALL FOUR PARAMETERS ON THE SAME AXES
# # ============================================================
# def figure_bsm_decoherence(n_values, mse, crb_values):
#     fig, ax = plt.subplots(figsize=FIGSIZE)
#     plot_parameter_group(
#         ax, n_values, mse, crb_values,
#         indices=[4, 5, 6, 7], legend_size=LEGEND_SIZE
#     )
#     ax.set_xlabel(
#         "Number of probe attempts per setting, $N$",
#         fontsize=LABEL_SIZE
#     )
#     fig.tight_layout()
#     fig.savefig(
#         OUTPUT_DIR / "mle_crb_bsm_decoherence_L4.pdf",
#         bbox_inches="tight"
#     )
#     plt.close(fig)

# # ============================================================
# # MONTE CARLO
# # ============================================================
# def plot_from_csv(csv_path):
#     """Regenerate figures from saved results, without Monte Carlo."""
#     names = ["w1", "w2", "w3", "w4", "b1", "b2", "b3", "Gamma"]
#     with Path(csv_path).open(newline="") as file:
#         rows = list(csv.DictReader(file))
#     n_values = np.array(sorted({int(row["N_attempts_per_probe_setting"])
#                                 for row in rows}))
#     data = {(int(row["N_attempts_per_probe_setting"]), row["parameter"]): row
#             for row in rows}
#     mse = np.array([[float(data[(int(n), name)]["MSE"])
#                      for name in names] for n in n_values])
#     crb_values = np.array([[float(data[(int(n), name)]["CRB"])
#                             for name in names] for n in n_values])
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#     figure_links(n_values, mse, crb_values)
#     figure_bsm_decoherence(n_values, mse, crb_values)
#     print("Figures regenerated from CSV:", OUTPUT_DIR.resolve())


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--trials",
#         type=int,
#         default=DEFAULT_TRIALS
#     )
#     parser.add_argument(
#         "--n-values",
#         type=int,
#         nargs="+",
#         default=DEFAULT_N_VALUES
#     )
#     parser.add_argument(
#         "--plot-only", type=Path, default=None, metavar="CSV",
#         help="Regenerate figures from an existing monte_carlo_summary.csv"
#     )
#     args = parser.parse_args()
#     if args.plot_only is not None:
#         plot_from_csv(args.plot_only)
#         return
#     if args.trials < 2:
#         parser.error("At least two Monte Carlo trials required.")
#     if any(n < 1 for n in args.n_values):
#         parser.error("All attempt counts must be positive.")
#     OUTPUT_DIR.mkdir(
#         parents=True,
#         exist_ok=True
#     )
#     rng = np.random.default_rng(SEED)
#     n_values = np.asarray(
#         args.n_values,
#         dtype=int
#     )
#     mse = np.zeros((len(n_values), 8))
#     bias = np.zeros_like(mse)
#     variance = np.zeros_like(mse)
#     crb_values = np.zeros_like(mse)
#     mse_se = np.zeros_like(mse)
#     closed_form_counts = np.zeros(len(n_values), dtype=int)
#     # --------------------------------------------------------
#     # Identifiability check
#     # --------------------------------------------------------
#     theta, J = theta_and_jacobian(BETA_TRUE)
#     F = total_fim(BETA_TRUE, 1000)
#     print("\nFour-link joint estimation model")
#     print("True parameters:", BETA_TRUE)
#     print("Window-level generation success probabilities:", ETA)
#     print("Storage times:", TIMES)
#     print(
#         "Jacobian rank:",
#         np.linalg.matrix_rank(J),
#         "/8"
#     )
#     print(
#         "FIM rank:",
#         np.linalg.matrix_rank(F),
#         "/8"
#     )
#     print(
#         "FIM condition number:",
#         np.linalg.cond(F)
#     )
#     if (
#         np.linalg.matrix_rank(J) != 8
#         or np.linalg.matrix_rank(F) != 8
#     ):
#         raise RuntimeError(
#             "Eight-parameter model is not locally identifiable."
#         )
#     # --------------------------------------------------------
#     # Monte Carlo estimation
#     # --------------------------------------------------------
#     for n_idx, N in enumerate(n_values):
#         print(f"\nRunning N = {N}")
#         estimates = np.empty(
#             (args.trials, 8)
#         )
#         for r in range(args.trials):
#             n_success, n_positive = simulate_counts(
#                 BETA_TRUE,
#                 int(N),
#                 rng
#             )
#             try:
#                 estimate, _, method = estimate_joint_mle(
#                     n_success,
#                     n_positive
#                 )
#             except RuntimeError as exc:
#                 raise RuntimeError(
#                     f"MLE failed at N={N}, trial={r+1}"
#                 ) from exc
#             estimates[r, :] = estimate
#             closed_form_counts[n_idx] += int(method == "closed_form")
#         # ----------------------------------------------------
#         # Estimation statistics
#         # ----------------------------------------------------
#         print(f"Closed-form MLE: {closed_form_counts[n_idx]}/{args.trials}; "
#               f"Numerical fallback: {args.trials - closed_form_counts[n_idx]}/{args.trials}")
#         errors = estimates - BETA_TRUE
#         squared_errors = errors ** 2
#         mean_estimate = estimates.mean(axis=0)
#         bias[n_idx, :] = (
#             mean_estimate - BETA_TRUE
#         )
#         variance[n_idx, :] = np.mean(
#             (estimates - mean_estimate) ** 2,
#             axis=0
#         )
#         mse[n_idx, :] = np.mean(
#             squared_errors,
#             axis=0
#         )
#         mse_se[n_idx, :] = (
#             squared_errors.std(axis=0, ddof=1)
#             / np.sqrt(args.trials)
#         )
#         crb_values[n_idx, :] = crb(
#             BETA_TRUE,
#             int(N)
#         )
#         # Verify MSE = variance + bias^2
#         error = np.max(np.abs(
#             mse[n_idx, :]
#             - variance[n_idx, :]
#             - bias[n_idx, :] ** 2
#         ))
#         if error > 1e-9:
#             raise AssertionError(
#                 f"MSE decomposition error: {error}"
#             )
#         print(
#             f"MSE/CRB(w1) = "
#             f"{mse[n_idx,0] / crb_values[n_idx,0]:.4f}"
#         )
#         print(
#             f"MSE/CRB(Gamma) = "
#             f"{mse[n_idx,7] / crb_values[n_idx,7]:.4f}"
#         )
#     # ========================================================
#     # SAVE NUMERICAL RESULTS
#     # ========================================================
#     csv_path = (
#         OUTPUT_DIR / "monte_carlo_summary.csv"
#     )
#     with csv_path.open("w", newline="") as file:
#         writer = csv.writer(file)
#         writer.writerow([
#             "N_attempts_per_probe_setting",
#             "parameter",
#             "true",
#             "bias",
#             "variance",
#             "MSE",
#             "MSE_MC_standard_error",
#             "CRB",
#             "MSE_over_CRB",
#             "closed_form_trials", "numerical_fallback_trials", "closed_form_fraction"
#         ])
#         names = [
#             "w1", "w2", "w3", "w4",
#             "b1", "b2", "b3", "Gamma"
#         ]
#         for n_idx, N in enumerate(n_values):
#             for k, name in enumerate(names):
#                 writer.writerow([
#                     N,
#                     name,
#                     BETA_TRUE[k],
#                     bias[n_idx, k],
#                     variance[n_idx, k],
#                     mse[n_idx, k],
#                     mse_se[n_idx, k],
#                     crb_values[n_idx, k],
#                     mse[n_idx, k] / crb_values[n_idx, k],
#                     closed_form_counts[n_idx],
#                     args.trials - closed_form_counts[n_idx],
#                     closed_form_counts[n_idx] / args.trials
#                 ])
#     # ========================================================
#     # GENERATE ONLY TWO FIGURES
#     # ========================================================
#     figure_links(
#         n_values,
#         mse,
#         crb_values
#     )
#     figure_bsm_decoherence(
#         n_values,
#         mse,
#         crb_values
#     )
#     print("\nResults saved to:", OUTPUT_DIR.resolve())
#     print("\nGenerated figures:")
#     print("1. mle_crb_links_gamma_L4.pdf")
#     print("2. mle_crb_bsm_decoherence_L4.pdf")
# if __name__ == "__main__":
#     main()

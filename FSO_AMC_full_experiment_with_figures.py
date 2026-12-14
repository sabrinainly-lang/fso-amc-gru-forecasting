"""
FSO_AMC_full_experiment_with_figures.py
=======================================
One self-contained script: runs the full deterministic 10-seed experiment suite
(Exp 1-7) of the paper and then draws all six figures.

    Fig. 1  Prediction-to-decision pipeline (schematic, no data)
    Fig. 2  Irradiance ACF vs. lag                         (Exp 2)
    Fig. 3  Forecasting RMSE vs. horizon, mean +/- 1 SD     (Exp 4)
    Fig. 4  AMC outage vs. decision guardband, +/- 1 SD     (Exp 6)
    Fig. 5  Forecasting RMSE vs. AMC outage (summary)       (Exp 6, same predictions)
    Fig. 6  Pooled threshold-proximity diagnostic           (Exp 6)

USAGE
-----
    python FSO_AMC_full_experiment_with_figures.py          # full run
    FSO_QUICK=1 python FSO_AMC_full_experiment_with_figures.py   # fast smoke test
                                                            # (2 seeds, short series, 1 epoch;
                                                            #  numbers are NOT the paper's)

Output: Fig1..Fig6 as PNG (300 dpi) and SVG in the working directory.
Requires: numpy, scipy, torch, matplotlib.

NOTES
-----
* Experimental logic, seeding and training are the validated deterministic version
  (SEEDS_10, strict determinism flags). The additions are only: (i) returning data
  already computed, (ii) horizon argument and seed-pooled boundary errors in Exp 6,
  (iii) per-seed RMSE of the SAME predictions used for the AMC decisions (so RMSE and
  outage in Fig. 5 come from the same models), (iv) the plotting pass.
* Because Exp 6 uses the 6-epoch protocol while the Exp 4 horizon sweep uses 5 epochs,
  the RMSE printed by Exp 6 can differ slightly from the Exp 4 value at the same horizon.
* Bit-identical numbers are only guaranteed on the same hardware/software stack.
* Runtime: roughly 130 small GRU trainings on CPU (minutes to hours depending on CPU).
"""

import os
import time
import copy
import numpy as np
import scipy.special as sp
import scipy.integrate as integrate
from scipy.stats import kstest, norm, ttest_rel
from scipy.optimize import brentq

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ==========================================
# 0. STRICT DETERMINISM & ENVIRONMENT SETUP
# ==========================================
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

QUICK = os.environ.get("FSO_QUICK") == "1"

SEEDS_10 = [42, 123, 999, 2024, 777, 101, 555, 888, 333, 666]          # original protocol (results unchanged for these seeds)
SEEDS_EXTRA = [11, 22, 33, 44, 55, 66, 88, 99, 111, 314,
               159, 265, 358, 979, 323, 846, 264, 1234, 2025, 4096]    # 20 additional seeds -> 30 total
N_SEEDS = int(os.environ.get("FSO_SEEDS", "30"))                        # set FSO_SEEDS=10 to reproduce the 10-seed tables
SEEDS = (SEEDS_10 + SEEDS_EXTRA)[:N_SEEDS]
N_SAMPLES = 25000
EPOCHS_MAIN = 6      # Exp 3 and Exp 6
EPOCHS_SWEEP = 5     # Exp 4 horizon sweep
HORIZONS = [1, 5, 10, 20, 50]
if QUICK:
    SEEDS = SEEDS[:2]
    N_SAMPLES = 4000
    EPOCHS_MAIN = EPOCHS_SWEEP = 1
    HORIZONS = [1, 10, 20]

def set_deterministic_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==========================================
# 1. PHYSICAL CHANNEL & CORRELATED GENERATOR
# ==========================================
def compute_gamma_gamma_params(Cn2=5e-14, L=1000.0, lam=1550e-9, D=0.045):
    """Plane-wave model used CONSISTENTLY for the Rytov variance and the aperture-averaged alpha, beta
    (Andrews-Phillips large-/small-scale scintillation model, plane wave, finite receiver aperture):
      sigma_R^2 = 1.23 Cn2 k^(7/6) L^(11/6),   d = sqrt(k D^2 / (4 L))
      alpha = [exp(0.49 s2 / (1 + 0.65 d^2 + 1.11 s2^(6/5))^(7/6)) - 1]^-1
      beta  = [exp(0.51 s2 (1 + 0.69 s2^(6/5))^(-5/6) / (1 + 0.90 d^2 + 0.62 d^2 s2^(6/5))^(5/6)) - 1]^-1
    """
    k = 2 * np.pi / lam
    s2 = 1.23 * Cn2 * (k**(7/6)) * (L**(11/6))
    d = np.sqrt(k * (D**2) / (4 * L))
    s125 = s2**(6/5)
    alpha = 1.0 / (np.exp(0.49 * s2 / ((1 + 0.65*d**2 + 1.11*s125)**(7/6))) - 1)
    beta = 1.0 / (np.exp(0.51 * s2 * ((1 + 0.69*s125)**(-5/6)) / ((1 + 0.90*d**2 + 0.62*d**2*s125)**(5/6))) - 1)
    return s2, alpha, beta

def generate_temporal_gamma_gamma(N, rho, alpha, beta, seed=42):
    np.random.seed(seed)
    Z_x, Z_y = np.zeros(N), np.zeros(N)
    W_x = np.random.normal(0, 1, N)
    W_y = np.random.normal(0, 1, N)

    Z_x[0], Z_y[0] = W_x[0], W_y[0]
    for t in range(1, N):
        Z_x[t] = rho * Z_x[t-1] + np.sqrt(1 - rho**2) * W_x[t]
        Z_y[t] = rho * Z_y[t-1] + np.sqrt(1 - rho**2) * W_y[t]

    Ux = norm.cdf(Z_x)
    Uy = norm.cdf(Z_y)

    from scipy.stats import gamma as gamma_dist
    X = gamma_dist.ppf(Ux, a=alpha, scale=1.0/alpha)
    Y = gamma_dist.ppf(Uy, a=beta, scale=1.0/beta)
    return X * Y

# ==========================================
# 2. EXP. 1: CHANNEL PHYSICS & K-S GOODNESS-OF-FIT
# ==========================================
def run_exp1_validation():
    print("==================================================")
    print("EXP 1: CHANNEL PHYSICS & GOODNESS-OF-FIT VALIDATION")
    print("==================================================")
    Cn2 = 5e-14
    sigma_R2, alpha, beta = compute_gamma_gamma_params(Cn2)
    I_series = generate_temporal_gamma_gamma(N=50000, rho=0.985, alpha=alpha, beta=beta, seed=42)

    def gamma_gamma_cdf(I_vals, a, b):
        cdf_list = []
        const_factor = 2 * (a * b)**((a + b) / 2.0) / (sp.gamma(a) * sp.gamma(b))
        for I in I_vals:
            if I <= 0:
                cdf_list.append(0.0)
                continue
            integrand = lambda x: const_factor * (x**((a + b)/2.0 - 1.0)) * sp.kv(a - b, 2.0 * np.sqrt(a * b * x))
            val, _ = integrate.quad(integrand, 0, I, limit=100)
            cdf_list.append(val)
        return np.array(cdf_list)

    eval_samples = I_series[:1000]
    ks_stat, p_val = kstest(eval_samples, lambda x: gamma_gamma_cdf(x, alpha, beta))

    expected_var = (1/alpha) + (1/beta) + (1/(alpha*beta))
    print(f"Refractive Index Structure Cn2 : {Cn2}")
    print(f"Rytov Variance (sigma_R2)      : {sigma_R2:.4f}")
    print(f"Derived Gamma-Gamma Params     : alpha = {alpha:.4f}, beta = {beta:.4f}")
    print(f"Empirical Mean (Target 1.0)    : {np.mean(I_series):.4f}")
    print(f"Empirical Var (Target {expected_var:.4f}): {np.var(I_series):.4f}")
    print(f"K-S Statistic                  : {ks_stat:.4f}")
    print(f"Descriptive P-Value (Copula)   : {p_val:.4f}\n")
    return sigma_R2, alpha, beta

# ==========================================
# 3. EXP. 2: IRRADIANCE TEMPORAL AUTOCORRELATION (ACF)
# ==========================================
def compute_acf(x, max_lag=20):
    x_arr = np.asarray(x, dtype=float)
    x_det = x_arr - np.mean(x_arr)
    denom = np.dot(x_det, x_det)
    if denom == 0:
        return np.zeros(max_lag + 1)
    acf_vals = [1.0]
    for lag in range(1, max_lag + 1):
        acf_vals.append(np.dot(x_det[:-lag], x_det[lag:]) / denom)
    return np.array(acf_vals)

def run_exp2_acf_sweep(alpha, beta):
    print("==================================================")
    print("EXP 2: IRRADIANCE TEMPORAL AUTOCORRELATION (ACF) SWEEP")
    print("==================================================")
    rhos = [0.90, 0.95, 0.985, 0.995]
    acf_curves_by_rho = {}                                   # >>> ADDED (for Fig. 2)
    for r in rhos:
        I_seq = generate_temporal_gamma_gamma(N=20000, rho=r, alpha=alpha, beta=beta, seed=42)
        acf_vals = compute_acf(I_seq, max_lag=20)
        acf_curves_by_rho[r] = acf_vals                      # >>> ADDED
        print(f"Latent Rho = {r:.3f} -> Irradiance ACF at Lag 1: {acf_vals[1]:.4f} | Lag 10: {acf_vals[10]:.4f}")
    print("")
    return acf_curves_by_rho                                 # >>> ADDED

# ==========================================
# 4. LIGHTWEIGHT GRU ARCHITECTURE & DATASET CREATION
# ==========================================
class LightweightGRU(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, output_size=1):
        super(LightweightGRU, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out

def create_dataset(series, lookback=16, horizon=10):
    X, Y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i:i+lookback])
        Y.append(series[i+lookback+horizon-1])
    return torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1), torch.tensor(np.array(Y), dtype=torch.float32).unsqueeze(-1)

# ==========================================
# 5. EXP. 3, 4, 5: FORECASTING, HORIZON & ZERO-SHOT GENERALIZATION
# ==========================================
def run_exp3_4_5_deterministic(alpha, beta):
    print("==================================================")
    print(f"EXP 3, 4 & 5: DETERMINISTIC {len(SEEDS)}-SEED FORECASTING & GENERALIZATION")
    print("==================================================")

    lookback = 16
    horizons = HORIZONS

    # --- EXP 3 ---
    exp3_gru_rmses, exp3_pers_rmses = [], []
    best_model_delta10 = None
    saved_X_te, saved_Y_te = None, None

    for s in SEEDS:
        set_deterministic_seed(s)
        g_loader = torch.Generator()
        g_loader.manual_seed(s)

        I_series = generate_temporal_gamma_gamma(N_SAMPLES, rho=0.985, alpha=alpha, beta=beta, seed=s)
        X_data, Y_data = create_dataset(I_series, lookback=lookback, horizon=10)

        tr_sz, val_sz = int(0.7 * len(X_data)), int(0.15 * len(X_data))
        X_tr, Y_tr = X_data[:tr_sz], Y_data[:tr_sz]
        X_val, Y_val = X_data[tr_sz:tr_sz+val_sz], Y_data[tr_sz:tr_sz+val_sz]
        X_te, Y_te = X_data[tr_sz+val_sz:], Y_data[tr_sz+val_sz:]

        set_deterministic_seed(s)
        model = LightweightGRU()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=128, shuffle=True, generator=g_loader)

        best_v_loss, best_w = float('inf'), None
        for ep in range(EPOCHS_MAIN):
            model.train()
            for bx, by in loader:
                optimizer.zero_grad()
                loss = nn.MSELoss()(model(bx), by)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                vl = nn.MSELoss()(model(X_val), Y_val).item()
                if vl < best_v_loss:
                    best_v_loss, best_w = vl, copy.deepcopy(model.state_dict())

        model.load_state_dict(best_w)
        model.eval()

        if s == SEEDS[0]:
            best_model_delta10 = copy.deepcopy(model)
            saved_X_te, saved_Y_te = X_te, Y_te

        with torch.no_grad():
            gru_p = model(X_te).numpy().flatten()
            y_t = Y_te.numpy().flatten()

        pers_p = X_te[:, -1, 0].numpy().flatten()

        exp3_gru_rmses.append(np.sqrt(np.mean((y_t - gru_p)**2)))
        exp3_pers_rmses.append(np.sqrt(np.mean((y_t - pers_p)**2)))

    t_stat_e3, p_val_e3 = ttest_rel(exp3_gru_rmses, exp3_pers_rmses)
    print(f"Exp 3 (Delta=10 across {len(SEEDS)} Seeds Deterministic):")
    print(f"  Persistence RMSE : {np.mean(exp3_pers_rmses):.4f} +/- {np.std(exp3_pers_rmses, ddof=1):.4f}")
    print(f"  GRU RMSE           : {np.mean(exp3_gru_rmses):.4f} +/- {np.std(exp3_gru_rmses, ddof=1):.4f}")
    print(f"  Paired t-test    : t = {t_stat_e3:.3f}, p-value = {p_val_e3:.4f}")
    verdict_e3 = "GRU Superior" if (p_val_e3 < 0.05 and np.mean(exp3_gru_rmses) < np.mean(exp3_pers_rmses)) else "No Significant Difference"
    print(f"  Statistical Verdict: {verdict_e3}\n")

    # --- EXP 4 ---
    print(f"Exp 4: {len(SEEDS)}-Seed Horizon Sweep (Rigorous Classification):")
    horizon_results = {"delta": [], "pers_mean": [], "pers_std": [],      # >>> ADDED (for Fig. 3)
                       "gru_mean": [], "gru_std": [], "p_value": [], "gru_all": [], "pers_all": []}
    for h in horizons:
        g_rmses_h, p_rmses_h = [], []
        for s in SEEDS:
            set_deterministic_seed(s)
            g_loader = torch.Generator()
            g_loader.manual_seed(s)

            I_series = generate_temporal_gamma_gamma(N_SAMPLES, rho=0.985, alpha=alpha, beta=beta, seed=s)
            X_data, Y_data = create_dataset(I_series, lookback=lookback, horizon=h)

            tr_sz, val_sz = int(0.7 * len(X_data)), int(0.15 * len(X_data))
            X_tr, Y_tr = X_data[:tr_sz], Y_data[:tr_sz]
            X_val, Y_val = X_data[tr_sz:tr_sz+val_sz], Y_data[tr_sz:tr_sz+val_sz]
            X_te, Y_te = X_data[tr_sz+val_sz:], Y_data[tr_sz+val_sz:]

            set_deterministic_seed(s)
            mdl = LightweightGRU()
            opt = torch.optim.Adam(mdl.parameters(), lr=0.001)
            loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=128, shuffle=True, generator=g_loader)

            best_v_loss, best_w = float('inf'), None
            for ep in range(EPOCHS_SWEEP):
                mdl.train()
                for bx, by in loader:
                    opt.zero_grad()
                    loss = nn.MSELoss()(mdl(bx), by)
                    loss.backward()
                    opt.step()
                mdl.eval()
                with torch.no_grad():
                    vl = nn.MSELoss()(mdl(X_val), Y_val).item()
                    if vl < best_v_loss:
                        best_v_loss, best_w = vl, copy.deepcopy(mdl.state_dict())

            mdl.load_state_dict(best_w)
            mdl.eval()

            with torch.no_grad():
                preds = mdl(X_te).numpy().flatten()
                yt = Y_te.numpy().flatten()
            p_preds = X_te[:, -1, 0].numpy().flatten()

            g_rmses_h.append(np.sqrt(np.mean((yt - preds)**2)))
            p_rmses_h.append(np.sqrt(np.mean((yt - p_preds)**2)))

        t_stat, p_val = ttest_rel(g_rmses_h, p_rmses_h)
        if p_val < 0.05:
            verdict = "Persistence Superior" if np.mean(p_rmses_h) < np.mean(g_rmses_h) else "GRU Superior"
        else:
            verdict = "No Significant Difference"

        horizon_results["delta"].append(h)                                   # >>> ADDED
        horizon_results["pers_mean"].append(float(np.mean(p_rmses_h)))
        horizon_results["pers_std"].append(float(np.std(p_rmses_h, ddof=1)))
        horizon_results["gru_mean"].append(float(np.mean(g_rmses_h)))
        horizon_results["gru_std"].append(float(np.std(g_rmses_h, ddof=1)))
        horizon_results["p_value"].append(float(p_val))
        horizon_results["gru_all"].append([float(v) for v in g_rmses_h]); horizon_results["pers_all"].append([float(v) for v in p_rmses_h])

        print(f"  Delta = {h:2d} | Pers RMSE: {np.mean(p_rmses_h):.4f} +/- {np.std(p_rmses_h, ddof=1):.4f} | "
              f"GRU RMSE: {np.mean(g_rmses_h):.4f} +/- {np.std(g_rmses_h, ddof=1):.4f} | p-val: {p_val:.4f} | Verdict: {verdict}")
    print("")

    # --- EXP 5: ZERO-SHOT CROSS-TURBULENCE GENERALIZATION ---
    print("Exp 5: Zero-Shot Cross-Turbulence Generalization (Using Delta=10 Model):")
    Cn2_unseen = 2e-13
    _, alpha_un, beta_un = compute_gamma_gamma_params(Cn2_unseen)
    I_unseen = generate_temporal_gamma_gamma(15000 if not QUICK else 3000, rho=0.985, alpha=alpha_un, beta=beta_un, seed=99)
    X_un, Y_un = create_dataset(I_unseen, lookback=16, horizon=10)

    best_model_delta10.eval()
    with torch.no_grad():
        unseen_preds = best_model_delta10(X_un).numpy().flatten()
        unseen_yt = Y_un.numpy().flatten()

    unseen_pers = X_un[:, -1, 0].numpy().flatten()
    g_un_rmse = np.sqrt(np.mean((unseen_yt - unseen_preds)**2))
    p_un_rmse = np.sqrt(np.mean((unseen_yt - unseen_pers)**2))

    print(f"  Unseen Severe Turbulence (Cn2 = {Cn2_unseen}):")
    print(f"  Persistence RMSE : {p_un_rmse:.4f}")
    print(f"  Zero-Shot GRU RMSE: {g_un_rmse:.4f}")
    print(f"  Error Reduction   : {(1 - g_un_rmse/p_un_rmse)*100:.2f}%\n")

    return best_model_delta10, saved_X_te, saved_Y_te, horizon_results

# ==========================================
# 6. EXP. 6: CLOSED-LOOP AMC & BOUNDARY ERROR ANALYSIS
# ==========================================
# ==========================================
# 6. AMC MODEL (unipolar IM/DD M-PAM), FORECASTER BANK, MATCHED-OPERATING-POINT ANALYSIS
# ==========================================
GBAR_DB = 30.0           # average electrical SNR (dB) at unit irradiance, i.e. SNR at the mean received optical power
TARGET_BER = 1e-3
TS_MS = 0.1              # ASSUMED sampling interval of the irradiance process (ms); see Exp. 9
M_MODES = [2, 4, 8, 16]
G_GRID = np.round(np.arange(-3.0, 4.0001, 0.1), 2)      # guardband sweep: 0-4 dB as requested; negative values only extend the curves so that
                                                        # operating points of the conservative (quantile) forecaster can be matched
BIN_EDGES_DB = [-np.inf, -9.0, -6.0, -3.0, 0.0, 3.0, np.inf]
BIN_NAMES = ["< -9", "-9..-6", "-6..-3", "-3..0", "0..3", "> 3"]
FC_NAMES = ["Persistence", "GRU", "GRU-log", "GRU-Q20", "AR(16)", "Oracle-CM"]


def q_func(x): return 0.5 * sp.erfc(x / np.sqrt(2))


def ber_mpam_im_dd(M, gamma_elec):
    r"""
    Unipolar intensity-modulation / direct-detection M-PAM (levels 0, 2P/(M-1), ..., 2P at mean optical power P;
    equally spaced, mid-point thresholds, Gray mapping, additive Gaussian noise of variance sigma^2).
    With gamma = (R P I)^2 / sigma^2 = gamma_bar * I^2 (electrical SNR at the instantaneous irradiance):
        SER = 2 (M-1)/M * Q( sqrt(gamma) / (M-1) ),     BER ~= SER / log2(M).
    (M = 2 reduces to OOK: BER = Q(sqrt(gamma)).)
    """
    if gamma_elec <= 0:
        return 0.5
    coeff = 2 * (M - 1) / (M * np.log2(M))
    return coeff * q_func(np.sqrt(gamma_elec) / (M - 1))


def find_snr_threshold(M, target_ber=TARGET_BER):
    func = lambda g_db: ber_mpam_im_dd(M, 10**(g_db/10)) - target_ber
    return brentq(func, 0.0, 80.0)


TH = {M: find_snr_threshold(M) for M in M_MODES}        # required electrical SNR (dB) for BER <= 1e-3


def amc_rate(pred, g_db):
    """AMC rule: pick the largest M whose threshold is met by the predicted SNR minus the guardband."""
    snr = GBAR_DB + 20 * np.log10(np.maximum(pred, 1e-6)) - g_db
    rate = np.zeros(len(pred), dtype=int)
    for r, M in enumerate(M_MODES, start=1):
        rate[snr >= TH[M]] = r
    return rate, snr


def amc_eval(pred, true, g_db):
    """Returns (spectral efficiency = mean delivered bits/symbol, outage %). Outage = no mode selected OR BER > target."""
    rate, _ = amc_rate(pred, g_db)
    act_snr = GBAR_DB + 20 * np.log10(np.maximum(true, 1e-6))
    thr = np.array([np.inf] + [TH[M] for M in M_MODES])
    ok = (rate > 0) & (act_snr >= thr[rate])
    return float(np.mean(rate * ok)), float(100.0 * np.mean(~ok))


def boundary_overshoot(pred, true):
    """Zero-guardband optimistic outages with a mode selected: predicted SNR minus the selected mode's threshold (dB)."""
    rate, snr = amc_rate(pred, 0.0)
    act_snr = GBAR_DB + 20 * np.log10(np.maximum(true, 1e-6))
    thr = np.array([np.inf] + [TH[M] for M in M_MODES])
    bad = (rate > 0) & (act_snr < thr[rate])
    return snr[bad] - thr[rate[bad]]


# ---------- forecasters ----------
def split_data(series, horizon, lookback=16):
    X, Y = create_dataset(series, lookback=lookback, horizon=horizon)
    n = len(X); tr, va = int(0.7 * n), int(0.15 * n)
    return X[:tr], Y[:tr], X[tr:tr+va], Y[tr:tr+va], X[tr+va:], Y[tr+va:]


def _pinball(pred, y, tau):
    e = y - pred
    return torch.mean(torch.maximum(tau * e, (tau - 1.0) * e))


def fit_gru(Xtr, Ytr, Xva, Yva, epochs, seed, mode="mse", tau=0.2):
    """mode 'mse'   : linear-domain MSE (the baseline of the original study; same procedure/seeds)
       mode 'log'   : inputs/targets in the log (dB) domain, MSE on ln(I); prediction = exp(output)
       mode 'pinball': linear-domain quantile (pinball) loss at level tau."""
    g_loader = torch.Generator(); g_loader.manual_seed(seed)
    set_deterministic_seed(seed)
    mdl = LightweightGRU()
    opt = torch.optim.Adam(mdl.parameters(), lr=0.001)
    if mode == "log":
        Xtr, Ytr, Xva, Yva = [torch.log(t.clamp_min(1e-3)) for t in (Xtr, Ytr, Xva, Yva)]
    loss_fn = (lambda p, y: _pinball(p, y, tau)) if mode == "pinball" else nn.MSELoss()
    loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=128, shuffle=True, generator=g_loader)
    best_v, best_w = float("inf"), None
    for _ in range(epochs):
        mdl.train()
        for bx, by in loader:
            opt.zero_grad(); loss_fn(mdl(bx), by).backward(); opt.step()
        mdl.eval()
        with torch.no_grad():
            v = loss_fn(mdl(Xva), Yva).item()
        if v < best_v:
            best_v, best_w = v, copy.deepcopy(mdl.state_dict())
    mdl.load_state_dict(best_w); mdl.eval()
    return mdl


def gru_predict(mdl, X, mode="mse"):
    """Returns (clipped prediction, number of raw negative outputs)."""
    with torch.no_grad():
        if mode == "log":
            return np.exp(mdl(torch.log(X.clamp_min(1e-3))).numpy().flatten()), 0
        raw = mdl(X).numpy().flatten()
    return np.maximum(raw, 0.0), int(np.sum(raw < 0.0))


def ar_predict(Xtr, Ytr, Xte):
    """Linear MMSE (least-squares) predictor on the 16-sample window (+ intercept), fitted on the training split."""
    A = np.hstack([Xtr[:, :, 0].numpy(), np.ones((len(Xtr), 1))]).astype(np.float64)
    w, *_ = np.linalg.lstsq(A, Ytr.numpy().astype(np.float64).ravel(), rcond=None)
    At = np.hstack([Xte[:, :, 0].numpy(), np.ones((len(Xte), 1))]).astype(np.float64)
    return np.maximum(At @ w, 0.0)


_CM_CACHE = {}
def oracle_condmean_table(horizon, alpha, beta, n=400000, n_bins=400):
    """Known-model reference: E[I_{t+h} | I_t] estimated by binning a long INDEPENDENT simulation (seed 7777) of the
    true generating process (the model, not the forecaster's training series, is what is 'known')."""
    if horizon not in _CM_CACHE:
        s = generate_temporal_gamma_gamma(n, 0.985, alpha, beta, seed=7777)
        x, y = s[:-horizon], s[horizon:]
        order = np.argsort(x); x, y = x[order], y[order]
        edges = np.linspace(0, len(x), n_bins + 1).astype(int)
        cx = np.array([x[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
        cy = np.array([y[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
        _CM_CACHE[horizon] = (cx, cy)
    return _CM_CACHE[horizon]


def forecaster_bank(s, h, alpha, beta, epochs):
    I = generate_temporal_gamma_gamma(N_SAMPLES, rho=0.985, alpha=alpha, beta=beta, seed=s)
    Xtr, Ytr, Xva, Yva, Xte, Yte = split_data(I, h)
    y = Yte.numpy().flatten(); last = Xte[:, -1, 0].numpy().flatten()
    P = {"Persistence": last}
    n_neg = 0
    for name, mode in (("GRU", "mse"), ("GRU-log", "log"), ("GRU-Q20", "pinball")):
        m = fit_gru(Xtr, Ytr, Xva, Yva, epochs, s, mode=mode, tau=0.2)
        P[name], nn_ = gru_predict(m, Xte, mode)
        if name == "GRU": n_neg = nn_
    P["AR(16)"] = ar_predict(Xtr, Ytr, Xte)
    cx, cy = oracle_condmean_table(h, alpha, beta)
    P["Oracle-CM"] = np.interp(last, cx, cy)
    return P, y, last, n_neg


def _paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3: return float("nan"), float("nan")
    t, p = ttest_rel(a[ok], b[ok]); return float(t), float(p)


def _curve_interp_out_at_eff(eff, out, target):
    o = np.argsort(eff); return np.interp(target, eff[o], out[o], left=np.nan, right=np.nan)


def _curve_out_at_eff_cons(eff, out, target):
    """Outage at a given efficiency on the conservative branch (guardband >= the efficiency-maximising guardband),
    where efficiency decreases monotonically with the guardband (the curve eff(g) is non-monotone overall)."""
    k = int(np.argmax(eff)); e = eff[k:][::-1]; o = out[k:][::-1]
    return np.interp(target, e, o, left=np.nan, right=np.nan)


def _curve_interp_eff_at_out(eff, out, target):
    o = np.argsort(out); return np.interp(target, out[o], eff[o], left=np.nan, right=np.nan)


def _curve_g_at_out(out, target):
    return np.interp(target, out[::-1], G_GRID[::-1], left=np.nan, right=np.nan)


def run_exp6_deterministic_amc(alpha, beta, horizon=10, label=""):
    print("==================================================")
    print(f"EXP 6: CLOSED-LOOP AMC, MATCHED OPERATING POINTS & BIAS ANALYSIS {label}")
    print("==================================================")
    print("Unipolar IM/DD M-PAM thresholds for BER<=1e-3 (electrical SNR, dB): " +
          ", ".join(f"M={M}: {TH[M]:.2f}" for M in M_MODES) + f" | mean SNR gamma_bar = {GBAR_DB:.1f} dB")
    print("Equivalent irradiance thresholds I_th = 10^((th-gamma_bar)/20): " +
          ", ".join(f"M={M}: {10**((TH[M]-GBAR_DB)/20):.3f}" for M in M_MODES) + "\n")

    ng = len(G_GRID)
    eff = {f: np.zeros((len(SEEDS), ng)) for f in FC_NAMES}
    out = {f: np.zeros((len(SEEDS), ng)) for f in FC_NAMES}
    rmse = {f: [] for f in FC_NAMES}
    pooled = {f: [] for f in FC_NAMES}; pooled_y, pooled_last = [], []
    bnd = {"GRU": [], "Persistence": []}
    tot_neg = tot_n = 0
    for si, s in enumerate(SEEDS):
        P, y, last, n_neg = forecaster_bank(s, horizon, alpha, beta, EPOCHS_MAIN)
        tot_neg += n_neg; tot_n += len(y)
        for f in FC_NAMES:
            rmse[f].append(float(np.sqrt(np.mean((y - P[f])**2))))
            for gi, g in enumerate(G_GRID):
                eff[f][si, gi], out[f][si, gi] = amc_eval(P[f], y, g)
            pooled[f].append(P[f])
        pooled_y.append(y); pooled_last.append(last)
        for f in ("GRU", "Persistence"):
            bnd[f].append(boundary_overshoot(P[f], y))
    pooled = {f: np.concatenate(v) for f, v in pooled.items()}
    py, plast = np.concatenate(pooled_y), np.concatenate(pooled_last)
    bnd = {f: np.concatenate(v) for f, v in bnd.items()}
    gi0, gi15 = int(np.where(G_GRID == 0.0)[0][0]), int(np.where(G_GRID == 1.5)[0][0])

    # ---- same-run RMSE ----
    print(f"Same-run forecasting RMSE (predictions that drive the AMC decisions, Delta={horizon}, mean +/- SD over {len(SEEDS)} seeds):")
    for f in FC_NAMES:
        _, p = _paired(rmse[f], rmse["Persistence"])
        print(f"  {f:12s}: {np.mean(rmse[f]):.4f} +/- {np.std(rmse[f], ddof=1):.4f}" + ("" if f == "Persistence" else f" | paired p vs Persistence = {p:.4f}"))
    print("")
    print(f"Negative raw GRU predictions (clipped to 0 before SNR/AMC): {tot_neg} of {tot_n} ({100.0*tot_neg/max(tot_n,1):.4f}%)\n")

    # ---- standard two guardbands (as before) ----
    for gi, gname in ((gi0, 0.0), (gi15, 1.5)):
        print(f"Guardband = {gname:.1f} dB ({len(SEEDS)}-Seed Deterministic), mean +/- SD:")
        for f in FC_NAMES:
            line = f"  {f:12s} eff {np.mean(eff[f][:, gi]):.3f} +/- {np.std(eff[f][:, gi], ddof=1):.3f} | outage {np.mean(out[f][:, gi]):6.2f}% +/- {np.std(out[f][:, gi], ddof=1):.2f}%"
            if f != "Persistence":
                _, pe = _paired(eff[f][:, gi], eff["Persistence"][:, gi]); _, po = _paired(out[f][:, gi], out["Persistence"][:, gi])
                line += f" | p(eff)={pe:.4f} p(out)={po:.4f}"
            print(line)
        print("")

    # ---- (1) matched operating points ----
    print(f"--- Matched-operating-point analysis (Delta={horizon}; guardband swept in 0.1 dB steps; per-seed linear interpolation) ---")
    matched = {"equal_eff": {}, "equal_out": {}, "target_out": {}}
    print("(a) Outage at the SAME spectral efficiency as Persistence run at guardband g_ref (conservative branch g >= efficiency-maximising g; mean over seeds; paired p vs Persistence):")
    for g_ref in (2.0, 3.0):
        gi = int(np.where(G_GRID == g_ref)[0][0])
        tgt = eff["Persistence"][:, gi]
        row = {"Persistence_eff": float(np.mean(tgt)), "Persistence": float(np.mean(out["Persistence"][:, gi]))}
        txt = f"  g_ref={g_ref:3.1f} dB: eff={np.mean(tgt):.3f} | Pers out={np.mean(out['Persistence'][:, gi]):6.2f}%"
        for f in FC_NAMES[1:]:
            o_f = np.array([_curve_out_at_eff_cons(eff[f][i], out[f][i], tgt[i]) for i in range(len(SEEDS))])
            _, p = _paired(o_f, out["Persistence"][:, gi])
            nv = int(np.sum(~np.isnan(o_f)))
            row[f] = (float(np.nanmean(o_f)) if nv else float("nan"), p, nv)
            txt += f" | {f} {row[f][0]:6.2f}% (p={p:.3f}, n={nv})"
        matched["equal_eff"][g_ref] = row; print(txt)
    print("(b) Spectral efficiency of each forecaster at the SAME outage as Persistence at guardband g_ref:")
    for g_ref in (0.0, 1.0, 1.5, 2.0, 3.0):
        gi = int(np.where(G_GRID == g_ref)[0][0])
        tgt = out["Persistence"][:, gi]
        row = {"Persistence_out": float(np.mean(tgt)), "Persistence": float(np.mean(eff["Persistence"][:, gi]))}
        txt = f"  g_ref={g_ref:3.1f} dB: out={np.mean(tgt):6.2f}% | Pers eff={np.mean(eff['Persistence'][:, gi]):.3f}"
        for f in FC_NAMES[1:]:
            e_f = np.array([_curve_interp_eff_at_out(eff[f][i], out[f][i], tgt[i]) for i in range(len(SEEDS))])
            _, p = _paired(e_f, eff["Persistence"][:, gi])
            nv = int(np.sum(~np.isnan(e_f)))
            row[f] = (float(np.nanmean(e_f)) if nv else float("nan"), p, nv)
            txt += f" | {f} {row[f][0]:.3f} (p={p:.3f}, n={nv})"
        matched["equal_out"][g_ref] = row; print(txt)
    print("(c) Forecaster-specific guardband: smallest guardband meeting a target outage, and the resulting efficiency:")
    for t_out in (10.0, 5.0, 2.0):
        row = {}
        txt = f"  target outage <= {t_out:4.1f}%:"
        for f in FC_NAMES:
            g_f = np.array([_curve_g_at_out(out[f][i], t_out) for i in range(len(SEEDS))])
            e_f = np.array([_curve_interp_eff_at_out(eff[f][i], out[f][i], t_out) for i in range(len(SEEDS))])
            nv = int(np.sum(~np.isnan(e_f)))
            row[f] = {"g": float(np.nanmean(g_f)) if nv else float("nan"), "eff": float(np.nanmean(e_f)) if nv else float("nan"),
                      "eff_sd": float(np.nanstd(e_f, ddof=1)) if nv > 1 else float("nan"), "n_valid": nv}
            if f != "Persistence":
                _, row[f]["p_eff_vs_pers"] = _paired(e_f, np.array([_curve_interp_eff_at_out(eff["Persistence"][i], out["Persistence"][i], t_out) for i in range(len(SEEDS))]))
            txt += f" | {f}: g={row[f]['g']:.2f} dB, eff={row[f]['eff']:.3f}" + ("" if f == "Persistence" else f" (p={row[f]['p_eff_vs_pers']:.3f}, n={nv})")
        matched["target_out"][t_out] = row; print(txt)
    print("")

    # ---- (2) conditional bias ----
    def to_db(v): return 10 * np.log10(np.maximum(v, 1e-3))
    ytrue_db, last_db = to_db(py), to_db(plast)
    def bin_idx(v_db): return np.digitize(v_db, BIN_EDGES_DB[1:-1])
    bias = {"by_true": {}, "by_current": {}}
    print(f"--- Conditional forecast bias (pooled over {len(SEEDS)} seeds, Delta={horizon}); bias = 10log10(pred/true) in dB; P(over) = P(pred > true) ---")
    for key, v_db, ttl in (("by_true", ytrue_db, "conditioned on TRUE future irradiance I(t+Delta)"),
                           ("by_current", last_db, "conditioned on CURRENT irradiance I(t)")):
        bi = bin_idx(v_db)
        print(f"  [{ttl}]")
        print("   bin (dB)  share% | " + " | ".join(f"{f:>11s}" for f in FC_NAMES))
        for b, nm in enumerate(BIN_NAMES):
            m = bi == b
            if m.sum() == 0: continue
            cells, rec = [], {"share": float(100 * m.mean())}
            for f in FC_NAMES:
                bdb = float(np.mean(to_db(pooled[f][m]) - ytrue_db[m])); pov = float(np.mean(pooled[f][m] > py[m]))
                rec[f] = {"bias_dB": bdb, "p_over": pov, "lin_bias": float(np.mean(pooled[f][m] - py[m]))}
                cells.append(f"{bdb:+6.2f}/{100*pov:3.0f}%")
            bias[key][nm] = rec
            print(f"   {nm:>8s} {rec['share']:6.1f} | " + " | ".join(f"{c:>11s}" for c in cells))
        print("   (cell = mean dB bias / P(over-prediction))\n")
    shrink = {f: float(np.std(pooled[f]) / np.std(py)) for f in FC_NAMES}
    print("Dispersion of forecasts relative to the truth, std(pred)/std(true): " + ", ".join(f"{f}: {shrink[f]:.3f}" for f in FC_NAMES))
    out0 = {f: {} for f in FC_NAMES}
    bi_t = bin_idx(ytrue_db)
    print("Zero-guardband outage rate (%) by true-irradiance bin (pooled):")
    print("   bin (dB) | " + " | ".join(f"{f:>11s}" for f in FC_NAMES))
    for b, nm in enumerate(BIN_NAMES):
        m = bi_t == b
        if m.sum() == 0: continue
        cells = []
        for f in FC_NAMES:
            rate, _ = amc_rate(pooled[f][m], 0.0)
            thr = np.array([np.inf] + [TH[M] for M in M_MODES])
            act = GBAR_DB + 20*np.log10(np.maximum(py[m], 1e-6))
            o = 100 * np.mean(~((rate > 0) & (act >= thr[rate]))); out0[f][nm] = float(o); cells.append(f"{o:6.1f}")
        print(f"   {nm:>8s} | " + " | ".join(f"{c:>11s}" for c in cells))
    print("")

    # ---- boundary proximity (as before; Persistence vs GRU, zero guardband) ----
    print(f"--- Boundary Error Proximity Analysis (all {len(SEEDS)} seeds pooled, Zero Guardband, Delta={horizon}) ---")
    _describe("Persistence", bnd["Persistence"]); _describe("GRU", bnd["GRU"])

    # ---- legacy summary structure for Figs. 4-6 ----
    amc_summary = {"guardband": [0.0, 1.5], "pers_out_mean": [], "pers_out_std": [], "gru_out_mean": [], "gru_out_std": [],
                   "pers_eff_mean": [], "gru_eff_mean": []}
    for gi in (gi0, gi15):
        amc_summary["pers_out_mean"].append(float(np.mean(out["Persistence"][:, gi]))); amc_summary["pers_out_std"].append(float(np.std(out["Persistence"][:, gi], ddof=1)))
        amc_summary["gru_out_mean"].append(float(np.mean(out["GRU"][:, gi]))); amc_summary["gru_out_std"].append(float(np.std(out["GRU"][:, gi], ddof=1)))
        amc_summary["pers_eff_mean"].append(float(np.mean(eff["Persistence"][:, gi]))); amc_summary["gru_eff_mean"].append(float(np.mean(eff["GRU"][:, gi])))
    same_run_rmse = {"pers": (float(np.mean(rmse["Persistence"])), float(np.std(rmse["Persistence"], ddof=1))),
                     "gru": (float(np.mean(rmse["GRU"])), float(np.std(rmse["GRU"], ddof=1)))}
    extra = {"eff": eff, "out": out, "rmse": rmse, "matched": matched, "bias": bias, "shrink": shrink, "out0_by_bin": out0,
             "boundary_counts": {f: int(len(v)) for f, v in bnd.items()}}
    return amc_summary, bnd["GRU"], bnd["Persistence"], same_run_rmse, extra


def _describe(name, errs):
    errs = np.asarray(errs)
    print(f"{name} Optimistic Outages Count: {len(errs)}")
    if len(errs) == 0:
        print(""); return
    print(f"  Mean Overshoot Distance            : {np.mean(errs):.3f} dB | Median: {np.median(errs):.3f} dB")
    print(f"  Outages with Overshoot <= 0.5 dB   : {np.sum(errs <= 0.5)/len(errs)*100:.2f}%")
    print(f"  Outages with Overshoot <= 1.0 dB   : {np.sum(errs <= 1.0)/len(errs)*100:.2f}%\n")


def run_exp4b_baselines(alpha, beta, horizon_results):
    """Reviewer point 3: strength of the learned baseline. Linear MMSE (AR-16) and known-model conditional-mean references,
    plus a longer-trained GRU (30 epochs, best-validation checkpoint) at the horizons where the 5-epoch GRU trails Persistence."""
    print("==================================================")
    print("EXP 4b: STRENGTH OF THE LEARNED BASELINE (AR(16), known-model E[I|I_t], longer-trained GRU)")
    print("==================================================")
    res = {}
    for hi, h in enumerate(HORIZONS):
        ar_r, cm_r, gl_r = [], [], []
        for s in SEEDS:
            I = generate_temporal_gamma_gamma(N_SAMPLES, rho=0.985, alpha=alpha, beta=beta, seed=s)
            Xtr, Ytr, Xva, Yva, Xte, Yte = split_data(I, h)
            y = Yte.numpy().flatten()
            ar_r.append(float(np.sqrt(np.mean((y - ar_predict(Xtr, Ytr, Xte))**2))))
            cx, cy = oracle_condmean_table(h, alpha, beta)
            cm_r.append(float(np.sqrt(np.mean((y - np.interp(Xte[:, -1, 0].numpy().flatten(), cx, cy))**2))))
            if h in (1, 5):
                m = fit_gru(Xtr, Ytr, Xva, Yva, 30, s, mode="mse")
                gl_r.append(float(np.sqrt(np.mean((y - gru_predict(m, Xte, "mse")[0])**2))))
        pers = horizon_results["pers_all"][hi]; gru5 = horizon_results["gru_all"][hi]
        row = {"pers": (np.mean(pers), np.std(pers, ddof=1)), "gru5": (np.mean(gru5), np.std(gru5, ddof=1)),
               "ar": (np.mean(ar_r), np.std(ar_r, ddof=1)), "cm": (np.mean(cm_r), np.std(cm_r, ddof=1))}
        row["p_ar_vs_pers"] = _paired(ar_r, pers)[1]; row["p_cm_vs_pers"] = _paired(cm_r, pers)[1]
        row["p_gru5_vs_ar"] = _paired(gru5, ar_r)[1]
        txt = (f"  Delta={h:2d} | Pers {row['pers'][0]:.4f} | GRU(5ep) {row['gru5'][0]:.4f} | AR(16) {row['ar'][0]:.4f} (p vs Pers {row['p_ar_vs_pers']:.4f}) "
               f"| Oracle-CM {row['cm'][0]:.4f} (p vs Pers {row['p_cm_vs_pers']:.4f}) | p(GRU5 vs AR) {row['p_gru5_vs_ar']:.4f}")
        if gl_r:
            row["gru30"] = (np.mean(gl_r), np.std(gl_r, ddof=1)); row["p_gru30_vs_pers"] = _paired(gl_r, pers)[1]
            txt += f" | GRU(30ep) {row['gru30'][0]:.4f} (p vs Pers {row['p_gru30_vs_pers']:.4f})"
        print(txt); res[h] = row
    print("")
    return res


def run_exp9_timescale(alpha, beta):
    """Reviewer point 4: physical time scale (explicit assumption TS_MS)."""
    print("==================================================")
    print("EXP 9: PHYSICAL TIME SCALE (ASSUMED SAMPLING INTERVAL Ts = %.3f ms)" % TS_MS)
    print("==================================================")
    rho = 0.985
    I = generate_temporal_gamma_gamma(200000, rho, alpha, beta, seed=42)
    acf = compute_acf(I, max_lag=200)
    lag_e = int(np.argmax(acf < np.exp(-1)))
    tau_lat = -1.0 / np.log(rho)
    print(f"Latent AR(1): rho={rho} -> 1/e correlation time = {tau_lat:.1f} samples = {tau_lat*TS_MS:.2f} ms")
    print(f"Irradiance ACF falls below 1/e at lag {lag_e} samples = {lag_e*TS_MS:.2f} ms")
    lam, L = 1550e-9, 1000.0
    fres = np.sqrt(lam * L)
    print(f"Fresnel scale sqrt(lambda L) = {fres*100:.2f} cm -> frozen-flow correlation time ~ {fres/5.0*1e3:.1f} ms at 5 m/s transverse wind; "
          f"Ts implied by rho at 5 m/s = {fres/5.0*1e3*(-np.log(rho)):.3f} ms")
    print("Horizon -> time: " + ", ".join(f"Delta={h}: {h*TS_MS:.1f} ms (latent corr {rho**h:.3f}, irradiance ACF {acf[h]:.3f})" for h in HORIZONS))
    print(f"Round-trip propagation delay for L=1 km: {2*L/3e8*1e6:.1f} us (negligible vs. Delta*Ts)\n")
    return {"tau_lat": tau_lat, "lag_e": lag_e, "acf": {h: float(acf[h]) for h in HORIZONS}}


# ==========================================
# 7. EXP. 7: HARDWARE INFERENCE LATENCY BENCHMARKING
# ==========================================
def run_exp7_latency_profiling(model):
    print("==================================================")
    print("EXP 7: HARDWARE INFERENCE LATENCY BENCHMARKING")
    print("==================================================")
    model.eval()
    dummy_input = torch.randn(1, 16, 1)
    n_warm, n_meas = (1000, 10000) if not QUICK else (50, 200)

    with torch.inference_mode():
        for _ in range(n_warm):
            _ = model(dummy_input)

    latencies = []
    with torch.inference_mode():
        for _ in range(n_meas):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

    mean_lat = np.mean(latencies)
    p99_lat = np.percentile(latencies, 99)

    print(f"Single-Sample Mean Inference Latency : {mean_lat:.3f} ms")
    print(f"99th Percentile Inference Latency    : {p99_lat:.3f} ms\n")

# ==========================================
# 8. FIGURES (plotting only; no experimental logic)
# ==========================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
})
C_PERS, C_GRU = "#0072B2", "#D55E00"      # Okabe-Ito, colour-blind safe


def _save(fig, name):
    fig.savefig(f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def make_fig1_pipeline(outfile="Fig1_System_Pipeline"):
    """Schematic of the prediction-to-decision pipeline (no data)."""
    fig, ax = plt.subplots(figsize=(9.0, 3.0))
    ax.set_xlim(0, 15.7); ax.set_ylim(0, 4.6); ax.axis("off")

    # background bands: MSE-optimised vs threshold-driven
    ax.add_patch(FancyBboxPatch((0.15, 0.25), 5.1, 3.5, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#e3f0fa", ec="#0072B2", lw=1.0, zorder=0))
    ax.add_patch(FancyBboxPatch((5.4, 0.25), 10.1, 3.5, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#fdeedd", ec="#D55E00", lw=1.0, zorder=0))
    ax.text(2.7, 4.08, "Optimised for MSE (continuous)", ha="center", fontsize=10, color="#00507c", weight="bold")
    ax.text(10.45, 4.08, "Threshold-driven (discrete decisions)", ha="center", fontsize=10, color="#9a4000", weight="bold")

    labels = ["Turbulent\nchannel\n$I(t)$",
              "Forecaster\nGRU or\nPersistence",
              "SNR\nestimate\n$\\hat\\gamma=\\bar\\gamma\\,\\hat I^{2}$",
              "AMC\ndecision\n$M^{*}$, $g$",
              "Actual\nchannel\n$\\gamma=\\bar\\gamma\\,I^{2}$",
              "BER /\nOutage"]
    w, gap, x0 = 2.05, 0.5, 0.4
    xs = [x0 + i * (w + gap) for i in range(6)]
    for x, txt in zip(xs, labels):
        ax.add_patch(FancyBboxPatch((x, 1.1), w, 1.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec="#333333", lw=1.2, zorder=2))
        ax.text(x + w/2, 2.05, txt, ha="center", va="center", fontsize=9, zorder=3)
    for x in xs[:-1]:
        ax.add_patch(FancyArrowPatch((x + w + 0.04, 2.05), (x + w + gap - 0.04, 2.05), arrowstyle="-|>",
                                     mutation_scale=14, lw=1.3, color="#333333", zorder=4))
    ax.text(2.7, 0.6, "RMSE evaluates this stage only", ha="center", fontsize=9, style="italic", color="#00507c")
    ax.text(10.45, 0.6, "Outage is decided here", ha="center", fontsize=9, style="italic", color="#9a4000")
    _save(fig, outfile)


def make_fig2_acf(acf_curves_by_rho, outfile="Fig2_ACF_vs_Lag"):
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    palette = ["#8ecae6", "#219ebc", "#fb8500", "#c1121f"]
    for (rho, acf_vals), col in zip(acf_curves_by_rho.items(), palette):
        lags = np.arange(len(acf_vals))
        ax.plot(lags, acf_vals, "-o", ms=3.4, lw=1.5, color=col, label=fr"$\rho={rho:.3f}$")
    ax.axhline(0, color="#999999", lw=0.7)
    ax.set_xlabel("Lag (samples)"); ax.set_ylabel("Irradiance autocorrelation")
    ax.set_title("Temporal Autocorrelation of Generated Irradiance")
    ax.grid(True, ls=":", lw=0.6, alpha=0.6)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_xlim(0, 20)
    fig.tight_layout()
    _save(fig, outfile)


def make_fig3_rmse_vs_horizon(h, outfile="Fig3_RMSE_vs_Horizon"):
    delta = np.array(h["delta"])
    pers, gru = np.array(h["pers_mean"]), np.array(h["gru_mean"])
    pers_sd, gru_sd = np.array(h["pers_std"]), np.array(h["gru_std"])
    sig = np.array(h["p_value"]) < 0.05

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.errorbar(delta, pers, yerr=pers_sd, fmt="-o", color=C_PERS, lw=1.8, ms=6, capsize=3, label="Persistence")
    ax.errorbar(delta, gru, yerr=gru_sd, fmt="-s", color=C_GRU, lw=1.8, ms=6, capsize=3, label="GRU")
    for i, d in enumerate(delta):
        if not sig[i]:
            ax.scatter([d], [pers[i]], s=220, facecolors="none", edgecolors="#888888", linewidths=1.3, zorder=5)
            ax.scatter([d], [gru[i]], s=220, facecolors="none", edgecolors="#888888", linewidths=1.3, zorder=5)
    ax.set_xscale("log"); ax.set_xticks(delta)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlabel(r"Forecast horizon $\Delta$ (samples)"); ax.set_ylabel("RMSE")
    ax.set_title(f"Forecasting RMSE vs. Horizon ({len(SEEDS)} seeds, mean $\\pm$ 1 SD)")
    ax.grid(True, which="both", ls=":", lw=0.6, alpha=0.6)
    ax.legend(frameon=False, loc="upper left")
    if not all(sig):
        ax.text(0.98, 0.04, "Circled: no significant paired difference (p $\\geq$ 0.05)", transform=ax.transAxes,
                ha="right", fontsize=8, color="#555555")
    fig.tight_layout()
    _save(fig, outfile)


def make_fig4_outage_vs_guardband(amc_by_h, outfile="Fig4_Outage_vs_Guardband"):
    horizons = sorted(amc_by_h.keys())
    fig, axes = plt.subplots(1, len(horizons), figsize=(4.3 * len(horizons), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(amc_by_h[horizons[0]]["guardband"]))
    width = 0.32
    for ax, hz in zip(axes, horizons):
        s = amc_by_h[hz]
        ax.bar(x - width/2, s["pers_out_mean"], width, yerr=s["pers_out_std"], capsize=4,
               color=C_PERS, label="Persistence", edgecolor="white")
        ax.bar(x + width/2, s["gru_out_mean"], width, yerr=s["gru_out_std"], capsize=4,
               color=C_GRU, label="GRU", edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels([f"{g:.1f} dB" for g in s["guardband"]])
        ax.set_xlabel("Decision guardband"); ax.set_title(fr"$\Delta$ = {hz}")
        ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.6)
    axes[0].set_ylabel("AMC outage probability (%)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Closed-Loop AMC Outage at the Evaluated Decision Guardbands (error bars: $\\pm$1 SD across seeds)", fontsize=10)
    fig.tight_layout()
    _save(fig, outfile)


def make_fig5_rmse_vs_outage(amc_by_h, rmse_by_h, outfile="Fig5_RMSE_vs_Outage"):
    """Zero-guardband outage vs. RMSE of the SAME predictions (from Exp 6); bars = +/-1 SD across seeds."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    hs = sorted(amc_by_h.keys())
    xs, ys = [], []
    for hz, mk in zip(hs, ["o", "s", "^", "D"]):
        s = amc_by_h[hz]
        (px, psd), (gx, gsd) = rmse_by_h[hz]["pers"], rmse_by_h[hz]["gru"]
        py, gy = s["pers_out_mean"][0], s["gru_out_mean"][0]
        pys, gys = s["pers_out_std"][0], s["gru_out_std"][0]
        xs += [px - psd, px + psd, gx - gsd, gx + gsd]; ys += [py - pys, py + pys, gy - gys, gy + gys]
        ax.plot([px, gx], [py, gy], color="gray", ls=":", lw=1.0, zorder=1)
        for x_, y_, xe, ye, col in ((px, py, psd, pys, C_PERS), (gx, gy, gsd, gys, C_GRU)):
            ax.errorbar(x_, y_, xerr=xe, yerr=ye, fmt="none", ecolor=col, elinewidth=1.0, capsize=2.5, alpha=0.8, zorder=2)
            ax.scatter(x_, y_, color=col, marker=mk, s=90, edgecolor="black", lw=0.6, zorder=3)
        ax.annotate(fr"$\Delta$ = {hz}: +{round(gy, 2) - round(py, 2):.2f} pp", (max(px + psd, gx + gsd), (py + gy) / 2),
                    xytext=(8, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8.5, color="dimgray")
    xr = max(xs) - min(xs); yr = max(ys) - min(ys)
    ax.set_xlim(min(xs) - 0.05 * xr, max(xs) + 0.40 * xr)
    ax.set_ylim(min(ys) - 0.05 * yr, max(ys) + 0.15 * yr)
    ax.set_xlabel("Forecasting RMSE (same predictions as the AMC loop)")
    ax.set_ylabel("AMC outage (%), zero guardband")
    ax.set_title("Lower Forecasting RMSE Does Not Imply\nLower Closed-Loop AMC Outage\n(mean $\\pm$ 1 SD across seeds)", fontsize=10)
    handles = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=C_PERS, markeredgecolor="black", ms=8, label="Persistence"),
               plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=C_GRU, markeredgecolor="black", ms=8, label="GRU")]
    ax.legend(handles=handles, loc="upper center", ncol=2, fontsize=8, frameon=False)
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, outfile)


def make_fig6_boundary_diagnostic(bnd_by_h, outfile="Fig6_Boundary_Diagnostic"):
    """bnd_by_h: {horizon: (errs_gru, errs_pers)} pooled over seeds, zero guardband."""
    horizons = sorted(bnd_by_h.keys())
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))

    ax = axes[0]
    xw = np.arange(len(horizons)); w = 0.32
    ax.bar(xw - w/2, [len(bnd_by_h[hz][1]) for hz in horizons], w, color=C_PERS, label="Persistence", edgecolor="white")
    ax.bar(xw + w/2, [len(bnd_by_h[hz][0]) for hz in horizons], w, color=C_GRU, label="GRU", edgecolor="white")
    ax.set_xticks(xw); ax.set_xticklabels([fr"$\Delta={hz}$" for hz in horizons])
    ax.set_ylabel("Optimistic-outage events\n(pooled over seeds, zero guardband)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.set_title("(a) Frequency"); ax.legend(frameon=False, loc="upper left")
    ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.6)

    ax = axes[1]
    labels, rows = [], []
    for hz in horizons:
        eg, ep = bnd_by_h[hz]
        for name, e in (("Pers.", ep), ("GRU", eg)):
            e = np.asarray(e)
            if len(e):
                lo = np.mean(e <= 0.5) * 100; mid = np.mean((e > 0.5) & (e <= 1.0)) * 100
                rows.append([lo, mid, 100 - lo - mid])
            else:
                rows.append([0.0, 0.0, 0.0])      # no events: draw nothing rather than a false 100 %
            labels.append(fr"$\Delta{{=}}{hz}$" + f"\n{name}")
    rows = np.array(rows); bottom = np.zeros(len(labels)); xpos = np.arange(len(labels))
    for i, (col, lab) in enumerate(zip(["#4c956c", "#f2c14e", "#c94c4c"], [r"$\leq 0.5$ dB", r"$0.5$-$1.0$ dB", r"$>1.0$ dB"])):
        ax.bar(xpos, rows[:, i], bottom=bottom, color=col, width=0.6, label=lab, edgecolor="white"); bottom += rows[:, i]
    ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel("Share of optimistic-outage events (%)")
    ax.set_ylim(0, 128)
    ax.set_title("(b) Proximity to threshold"); ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=8)
    ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.6)

    ax = axes[2]
    ax.bar(xw - w/2, [np.mean(bnd_by_h[hz][1]) if len(bnd_by_h[hz][1]) else 0 for hz in horizons], w, color=C_PERS, label="Persistence", edgecolor="white")
    ax.bar(xw + w/2, [np.mean(bnd_by_h[hz][0]) if len(bnd_by_h[hz][0]) else 0 for hz in horizons], w, color=C_GRU, label="GRU", edgecolor="white")
    ax.set_xticks(xw); ax.set_xticklabels([fr"$\Delta={hz}$" for hz in horizons])
    ax.set_ylabel("Mean overshoot distance (dB)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.set_title("(c) Mean overshoot\n(optimistic outages only)", fontsize=10); ax.legend(frameon=False, loc="upper left")
    ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.6)

    fig.suptitle("Pooled Threshold-Proximity Diagnostic (Zero Guardband)")
    fig.tight_layout()
    _save(fig, outfile)


FC_COLORS = {"Persistence": "#0072B2", "GRU": "#D55E00", "GRU-log": "#009E73", "GRU-Q20": "#CC79A7",
             "AR(16)": "#E69F00", "Oracle-CM": "#444444"}
FC_MARK = {"Persistence": "o", "GRU": "s", "GRU-log": "^", "GRU-Q20": "v", "AR(16)": "D", "Oracle-CM": "x"}


def make_fig7_outage_vs_efficiency(extra_by_h, outfile="Fig7_Outage_vs_Efficiency"):
    """Column-width figure: one panel per horizon, stacked; guardband swept (curves run from g=-3 dB to g=4 dB)."""
    hs = sorted(extra_by_h.keys())
    fig, axes = plt.subplots(len(hs), 1, figsize=(3.5, 2.05 * len(hs)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, hz in zip(axes, hs):
        e = extra_by_h[hz]
        for f in FC_NAMES:
            ex, ox = e["eff"][f].mean(0), e["out"][f].mean(0)
            k = int(np.argmax(ex))
            ax.plot(ex[k:], ox[k:], "-", color=FC_COLORS[f], lw=1.3, label=f)          # conservative branch (g >= g_peak)
            ax.plot(ex[:k + 1], ox[:k + 1], ":", color=FC_COLORS[f], lw=0.8)             # aggressive branch
            for g, filled in ((0.0, True), (1.5, False)):
                gi = int(np.where(G_GRID == g)[0][0])
                ax.plot(ex[gi], ox[gi], FC_MARK[f] if f != "Oracle-CM" else "+", color=FC_COLORS[f], ms=4.5,
                        mfc=FC_COLORS[f] if filled else "white", mew=1.0)
        ax.set_ylabel("Outage (%)"); ax.set_title(fr"$\Delta$ = {hz} ({hz * TS_MS:.0f} ms)", fontsize=8, pad=2)
        ax.set_yscale("log"); ax.set_ylim(0.3, 60); ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Spectral efficiency (bits/symbol)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6.2, loc="lower left", ncol=2)
    fig.tight_layout(h_pad=0.6); _save(fig, outfile)


def make_fig8_conditional_bias(extra_by_h, hz=10, outfile="Fig8_Conditional_Bias"):
    b = extra_by_h[hz]["bias"]["by_true"]
    names = [n for n in BIN_NAMES if n in b]
    fcs = ["Persistence", "GRU", "GRU-log", "GRU-Q20", "Oracle-CM"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w = 0.16; x = np.arange(len(names))
    for i, f in enumerate(fcs):
        ax.bar(x + (i - 2) * w, [b[n][f]["bias_dB"] for n in names], w, color=FC_COLORS[f], label=f, edgecolor="white", lw=0.3)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6.5); ax.tick_params(labelsize=7)
    ax.set_xlabel(r"True irradiance bin, $10\log_{10}I(t+\Delta)$ (dB)", fontsize=7.5)
    ax.set_ylabel("Mean bias, pred $-$ true (dB)", fontsize=7.5)
    ax.axhline(0, color="k", lw=0.7); ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
    ax.legend(frameon=False, fontsize=6.2, ncol=2, loc="upper right")
    fig.tight_layout(); _save(fig, outfile)


def make_all_figures(acf_curves, horizon_results, amc_by_h, rmse_by_h, bnd_by_h, extra_by_h=None):
    make_fig1_pipeline()
    make_fig2_acf(acf_curves)
    make_fig3_rmse_vs_horizon(horizon_results)
    make_fig4_outage_vs_guardband(amc_by_h)
    make_fig5_rmse_vs_outage(amc_by_h, rmse_by_h)
    make_fig6_boundary_diagnostic(bnd_by_h)
    if extra_by_h:
        make_fig7_outage_vs_efficiency(extra_by_h)
        make_fig8_conditional_bias(extra_by_h)
    print("Figures 1-8 saved (PNG + SVG) in the working directory.")

# ==========================================
# MAIN EXECUTION SCRIPT
# ==========================================
if __name__ == "__main__":
    import json
    sigma_R2, alpha, beta = run_exp1_validation()
    acf_curves = run_exp2_acf_sweep(alpha, beta)
    model, X_te, Y_te, horizon_results = run_exp3_4_5_deterministic(alpha, beta)
    exp4b = run_exp4b_baselines(alpha, beta, horizon_results)

    amc_by_h, rmse_by_h, bnd_by_h, extra_by_h = {}, {}, {}, {}
    for hz in (10, 20):
        lbl = "(Delta=10, Baseline Horizon)" if hz == 10 else "(Delta=20, Longer Horizon)"
        amc_summary, errs_gru, errs_pers, same_run_rmse, extra = run_exp6_deterministic_amc(alpha, beta, horizon=hz, label=lbl)
        amc_by_h[hz] = amc_summary; rmse_by_h[hz] = same_run_rmse; bnd_by_h[hz] = (errs_gru, errs_pers); extra_by_h[hz] = extra

    timescale = run_exp9_timescale(alpha, beta)
    run_exp7_latency_profiling(model)
    make_all_figures(acf_curves, horizon_results, amc_by_h, rmse_by_h, bnd_by_h, extra_by_h)

    def _j(o):
        if isinstance(o, dict): return {str(k): _j(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [_j(v) for v in o]
        if isinstance(o, np.ndarray): return _j(o.tolist())
        if isinstance(o, (np.floating, np.integer)): return o.item()
        return o
    for h, e in extra_by_h.items():
        np.savez(f"curves_per_seed_h{h}.npz", guardband_dB=G_GRID, seeds=np.array(SEEDS),
                 **{f"eff_{f}": e["eff"][f] for f in FC_NAMES}, **{f"out_{f}": e["out"][f] for f in FC_NAMES})
    with open("results_revision.json", "w") as fh:
        json.dump(_j({"exp4": {k: v for k, v in horizon_results.items() if not k.endswith("_all")}, "exp4b": exp4b,
                      "exp6": {h: {k: v for k, v in e.items() if k not in ("eff", "out", "rmse")} for h, e in extra_by_h.items()},
                      "curves": {h: {"eff": {f: e["eff"][f].mean(0) for f in FC_NAMES}, "out": {f: e["out"][f].mean(0) for f in FC_NAMES},
                                     "rmse": {f: (np.mean(e["rmse"][f]), np.std(e["rmse"][f], ddof=1)) for f in FC_NAMES}} for h, e in extra_by_h.items()},
                      "timescale": timescale}), fh, indent=1)
    print("Numerical results saved to results_revision.json")

Supplementary material - "Forecasting Accuracy Versus Closed-Loop Outage in Predictive Adaptive Modulation for FSO Links"

Run:   python FSO_AMC_full_experiment_with_figures.py        (30 seeds, ~45 min on 2 CPU cores, PyTorch >= 2.x, deterministic CPU mode)
       FSO_QUICK=1 python ...   smoke test (2 seeds, short)
Outputs: run log (stdout), Fig*.png/svg, results_revision.json, curves_per_seed_h10/20.npz (per-seed efficiency/outage vs guardband).

Figure numbering of the paper vs. file names:
  Fig.1 = Fig1_System_Pipeline   Fig.2 = Fig2_ACF_vs_Lag   Fig.3 = Fig3_RMSE_vs_Horizon
  Fig.4 = Fig7_Outage_vs_Efficiency   Fig.5 = Fig8_Conditional_Bias
  Fig4_Outage_vs_Guardband, Fig5_RMSE_vs_Outage, Fig6_Boundary_Diagnostic are additional (not in the paper).
Files in this folder were produced by one full run; a second full run reproduced Exp. 3-5 identically.
Assumption: sampling interval Ts = 0.1 ms (TS_MS in the script); gamma_bar = 30 dB; receiver aperture D = 4.5 cm; plane-wave model.

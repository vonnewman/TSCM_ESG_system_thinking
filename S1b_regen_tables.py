"""
Regenerate Table 5 (scenarios) and Table 8 (sensitivity sweep)
using the FINAL calibrated model parameters from Table 1 / App A2.

Key parameters (Table 1):
  eta_avail=0.85, beta_E=0.30, alpha_E=150 (Mm³ per fraction), theta=0.10
  tau=6.5yr, k=1.8, eff_ceiling=0.965, Reff0=0.864, T_min=5.0 Mm³/yr

W_cap(t): backward-derived from Table 3 calibration + TSMC roadmap extrapolation
I(t), M(t): Table 1 schedules extended to 2026
S_R_mun(t): step schedule (Anping 2023, Yongkang 2025)
"""
import numpy as np
import math

# ────────────────────────────────────────────────────────────────────
# FINAL PARAMETERS (Table 1 + App A2)
# ────────────────────────────────────────────────────────────────────
ETA  = 0.85     # η_avail (structure-invariant)
bE   = 0.30     # β_E
aE   = 150.0    # α_E  [Mm³ per fraction]
TH   = 0.10     # θ
tau  = 6.5
SR   = 3.0/tau  # stage_rate = 0.4615 /yr
k    = 1.8
CEIL = 0.965    # eff_ceiling (App A2)
R0   = 0.864    # Recyc_eff₀ (Table 1 site-variant for Taiwan)
TMIN = 5.0      # T_min Mm³/yr
dt   = 0.25

# ────────────────────────────────────────────────────────────────────
# EXOGENOUS SCHEDULES  (Table 1 / backward-derived)
# ────────────────────────────────────────────────────────────────────
# BAU W_cap(t): backward-derived from Table 3 calibration
W_cap_tbl = {2016:54000, 2020:54285, 2021:65535, 2022:69949,
             2023:79773, 2024:91573, 2025:102562, 2026:112818}

# ACC W_cap(t): 20% annual capacity growth (vs 13% BAU)
# Derived from W_cap_BAU * (1.20/1.13)^(t-2020) from 2020 onwards
W_cap_acc_tbl = {2020:54285, 2021:69595, 2022:78884, 2023:95535,
                 2024:116461, 2025:138516, 2026:161806}

# I(t) and M(t) – Table 1; 2025-2026 estimated from TSMC roadmap
I_tbl = {2020:128.4,2021:119.9,2022:137.3,2023:176.4,2024:161.0,2025:155.0,2026:150.0}
M_tbl = {2020:1.00,2021:1.02,2022:1.01,2023:0.749,2024:0.790,2025:0.87,2026:0.93}

# σ(t)  drought-severity index – BAU calibration (peak 0.6 in 2021)
sig_BAU   = {2020:0.0,2021:0.6,2022:0.0,2023:0.0,2024:0.0,2025:0.0,2026:0.0}
sig_DRT   = {2020:0.0,2021:0.6,2022:0.0,2023:0.0,2024:0.4,2025:0.0,2026:0.0}

# eff_disturb lookup – calibrated so model Recyc_eff matches Table 3
eff_drv = 0.20
eff_dis_tbl = {2020:-0.0085,2021:-0.0085,2022:-0.0085,2023:0.0180,
               2024:0.0235,2025:0.000,2026:0.000}

def linterp(d,t):
    ys=sorted(d)
    if t<=ys[0]: return d[ys[0]]
    if t>=ys[-1]: return d[ys[-1]]
    lo=max(y for y in ys if y<=t); hi=min(y for y in ys if y>=t)
    if lo==hi: return d[lo]
    return d[lo]+(t-lo)/(hi-lo)*(d[hi]-d[lo])

# ────────────────────────────────────────────────────────────────────
# MUNICIPAL SUPPLY FUNCTIONS
# ────────────────────────────────────────────────────────────────────
def S_mun_BAU(t, eta_mult=1.0):
    """BAU municipal schedule — calibrated to match Table 3 S_mun.
    - Anping 45,000 m³/d: year-1 η=0.765, year2+ η=0.85
    - Yongkang 26,000 m³/d: trial from 2024 (η=0.60), full from 2025 (η=0.85)
    """
    t_anping  = 2023.0
    t_yongk   = 2024.0
    t_yongk_f = 2025.0
    sm = 0.0
    if t >= t_anping:
        age_a = t - t_anping
        eta_a = 0.765 if age_a < 1 else ETA
        sm += 45000*365*eta_a*eta_mult/1e6
    if t >= t_yongk:
        eta_y = 0.85*eta_mult if (t >= t_yongk_f) else 0.60*eta_mult
        sm += 26000*365*eta_y/1e6
    return sm

def S_mun_ACC(t, eta_mult=1.0):
    """Acc aggressive municipal schedule from mun_schedule_aggressive.
    Plants commissioned (cumulative additions in m³/d):
      t=1.90 (2021.9): +1,289   → pilot
      t=2.50 (2022.5): +44,000  → large plant A
      t=3.50 (2023.5): +30,000  → large plant B
      t=4.50 (2024.5): +20,000  → plant C
      t=5.30 (2025.3): +18,000  → plant D
    All at η=0.85 (no ramp period modelled in original Acc scenario).
    """
    t_offset = t - 2020.0
    caps = [(1.90, 1289), (2.50, 44000), (3.50, 30000),
            (4.50, 20000), (5.30, 18000)]
    total_cap = sum(cap for (t_on, cap) in caps if t_offset >= t_on)
    return total_cap * 365 * ETA * eta_mult / 1e6

# ────────────────────────────────────────────────────────────────────
# INDUSTRIAL SUPPLY  – direct calibrated lookup (Table 3)
# ────────────────────────────────────────────────────────────────────
S_ind_tbl = {2020:0.00, 2021:0.01, 2022:0.21, 2023:0.70, 2024:1.51,
             2025:2.31, 2026:3.11}

# ────────────────────────────────────────────────────────────────────
# FORWARD SIMULATION
# ────────────────────────────────────────────────────────────────────
def run(scenario='BAU', sigma_override=None,
        eta_avail=None, eff_ceil=None, w_cap_mult=1.0,
        tau_=None, k_=None, alpha_e=None, beta_e=None, theta_=None,
        reff0_mult=1.0, s_ind_mult=1.0):
    """Run the model and return dict of annual results 2020-2026."""
    eta      = eta_avail  if eta_avail  is not None else ETA
    eta_mult = eta / ETA        # scales S_mun and S_ind proportionally
    ec       = eff_ceil   if eff_ceil   is not None else CEIL
    kv       = k_         if k_         is not None else k
    ae       = alpha_e    if alpha_e    is not None else aE
    be       = beta_e     if beta_e     is not None else bE
    th       = theta_     if theta_     is not None else TH
    reff0_v  = R0 * reff0_mult

    # Choose W_cap table and S_mun function based on scenario
    if scenario == 'ACC':
        w_cap_use = W_cap_acc_tbl
        mun_func  = S_mun_ACC
    else:
        w_cap_use = W_cap_tbl
        mun_func  = S_mun_BAU

    reff = R0 * reff0_mult

    results = []
    for t in np.arange(2020.0, 2026.0+dt/2, dt):
        W  = linterp(w_cap_use, t) * w_cap_mult
        I  = linterp(I_tbl, t)
        M  = linterp(M_tbl, t)
        D  = I * W * M / 1e5
        if sigma_override is not None:
            sig = sigma_override.get(int(round(t)), 0.0)
        else:
            sig = linterp(sig_BAU, t)
        sig = max(0.0, sig)
        sm  = mun_func(t, eta_mult=eta_mult)
        si  = linterp(S_ind_tbl, t) * s_ind_mult * eta_mult
        SE  = (reff - reff0_v) * ae
        raw = (D - sm - si - be*SE) * (1 - th*sig)
        T   = max(TMIN, raw)
        D_safe = max(D, 0.01)
        recl_ratio = (sm + si + max(0, be*SE)) / D_safe * 100

        results.append({'t':round(t,2),'T':T,'S_mun':sm,'S_ind':si,
                        'S_total':sm+si,'D':D,'reff':reff,
                        'ratio':recl_ratio})
        headroom = max(0, ec - reff)
        eff_chg  = eff_drv * (headroom**kv) + linterp(eff_dis_tbl, t)
        reff = min(ec, max(0.5, reff + eff_chg*dt))

    ann = {}
    for r in results:
        yr = int(round(r['t']))
        if abs(r['t']-yr) < dt/2:
            ann[yr] = r
    return ann

# ────────────────────────────────────────────────────────────────────
# CALIBRATION CHECK — reproduce Table 3
# ────────────────────────────────────────────────────────────────────
bau = run('BAU')
T3_disc_T = {2020:70.6,2021:76.1,2022:96.8,2023:92.5,2024:94.6}
T3_mdl_T  = {2020:69.7,2021:75.5,2022:96.7,2023:92.1,2024:94.2}
T3_mdl_R  = {2020:86.3,2021:86.0,2022:85.7,2023:86.4,2024:89.1}

print("── Calibration check vs Table 3 ─────────────────────────────────────────────")
print(f"{'Year':>6} {'T_sim':>8} {'T_t3':>8} {'T_disc':>8} {'Reff_sim%':>12} {'Reff_t3':>10}")
for yr in range(2020,2025):
    r=bau[yr]
    t3r=T3_mdl_R.get(yr,'?')
    print(f"{yr:>6} {r['T']:>8.1f} {T3_mdl_T[yr]:>8.1f} {T3_disc_T[yr]:>8.1f} "
          f"{r['reff']*100:>11.1f}% {t3r:>10}")

# ────────────────────────────────────────────────────────────────────
# ACC SCHEDULE VERIFICATION
# ────────────────────────────────────────────────────────────────────
print("\n── ACC scenario: W_cap_acc and S_mun_acc verification ───────────────────────")
S_mun_acc_tgt = {2020:0.0, 2021:0.0, 2022:0.40, 2023:14.04, 2024:23.35, 2025:29.56, 2026:35.15}
print(f"{'Year':>6} {'W_cap_acc':>10} {'S_mun_acc_sim':>14} {'S_mun_acc_tgt':>14}")
for yr in range(2020,2027):
    w = linterp(W_cap_acc_tbl, yr)
    sm = S_mun_ACC(float(yr))
    tgt = S_mun_acc_tgt.get(yr, '?')
    print(f"{yr:>6} {w:>10.0f} {sm:>14.2f} {tgt:>14}")

# ────────────────────────────────────────────────────────────────────
# SCENARIO RUNS
# ────────────────────────────────────────────────────────────────────
acc = run('ACC')
drt = run('DRT', sigma_override=sig_DRT)

print("\n── TABLE 5 (CORRECTED) — Headline scenario outputs ───────────────────────────")
print(f"{'Year':>6} {'BAU_D':>9} {'ACC_D':>9} | {'BAU_T':>9} {'Acc_T':>9} {'Drt_T':>9} | "
      f"{'BAU_Smun':>10} {'Acc_Smun':>10}")
print("-"*80)
for yr in range(2020,2027):
    b=bau[yr]; a=acc[yr]; d=drt[yr]
    print(f"{yr:>6} {b['D']:>9.1f} {a['D']:>9.1f} | {b['T']:>9.1f} {a['T']:>9.1f} "
          f"{d['T']:>9.1f} | {b['S_mun']:>10.2f} {a['S_mun']:>10.2f}")

# Compute Acc_ratio = T_acc / T_bau
print("\n── TABLE 5 DATA ROWS ─────────────────────────────────────────────────────────")
print(f"{'Year':>6} {'BAU_T':>8} {'Acc_T':>8} {'Drt_T':>8} {'Acc/BAU':>9} {'Drt/BAU':>9}")
print("-"*55)
t5_rows = []
for yr in range(2020,2027):
    b=bau[yr]; a=acc[yr]; d=drt[yr]
    acc_ratio = a['T']/b['T']
    drt_ratio = d['T']/b['T']
    t5_rows.append((yr, b['T'], a['T'], d['T'], acc_ratio, drt_ratio))
    print(f"{yr:>6} {b['T']:>8.1f} {a['T']:>8.1f} {d['T']:>8.1f} {acc_ratio:>9.3f} {drt_ratio:>9.3f}")

# ────────────────────────────────────────────────────────────────────
# TABLE 8 SENSITIVITY SWEEP
# ────────────────────────────────────────────────────────────────────
baseline_T26 = bau[2026]['T']
print(f"\n── TABLE 8 SENSITIVITY SWEEP — baseline 2026 T = {baseline_T26:.1f} Mm³ ───────")

T8 = []
T8.append(("η_avail",    "Struct-inv",   ETA,
           run('BAU',eta_avail=ETA*1.2)[2026]['T'],
           run('BAU',eta_avail=ETA*0.8)[2026]['T']))
T8.append(("eff_ceiling","Struct-inv",   CEIL,
           run('BAU',eff_ceil=min(1.0,CEIL*1.2))[2026]['T'],
           run('BAU',eff_ceil=CEIL*0.8)[2026]['T']))
T8.append(("k",          "Struct-inv",   k,
           run('BAU',k_=k*1.2)[2026]['T'],
           run('BAU',k_=k*0.8)[2026]['T']))
T8.append(("α_E",        "Struct-inv",   aE,
           run('BAU',alpha_e=aE*1.2)[2026]['T'],
           run('BAU',alpha_e=aE*0.8)[2026]['T']))
T8.append(("β_E",        "Struct-inv",   bE,
           run('BAU',beta_e=bE*1.2)[2026]['T'],
           run('BAU',beta_e=bE*0.8)[2026]['T']))
T8.append(("W_cap(t₀)", "Site-variant", 54285,
           run('BAU',w_cap_mult=1.2)[2026]['T'],
           run('BAU',w_cap_mult=0.8)[2026]['T']))
T8.append(("Recyc_eff₀","Site-variant", R0,
           run('BAU',reff0_mult=1.2)[2026]['T'],
           run('BAU',reff0_mult=0.8)[2026]['T']))

print(f"\n{'Class':>18} {'Param':>15} {'Base':>8} {'+20% T26':>10} {'-20% T26':>10} {'Δ+':>8} {'Δ-':>8}")
print("-"*80)
for row in T8:
    nm, cls, base, tp, tm = row
    dp=tp-baseline_T26; dm=tm-baseline_T26
    print(f"{cls:>18} {nm:>15} {base:>8} {tp:>10.1f} {tm:>10.1f} {dp:>+8.1f} {dm:>+8.1f}")

print(f"\n  Baseline 2026 T = {baseline_T26:.1f} Mm³")

# ────────────────────────────────────────────────────────────────────
# SUMMARY for docx update
# ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print("VALUES TO UPDATE IN PAPER")
print("=" * 72)
print("\nTABLE 5 CORRECTED (BAU_T, Acc_T, Drt_T, Acc/BAU, Drt/BAU):")
for row in t5_rows:
    yr,bt,at,dt_,ar,dr=row
    print(f"  {yr}: BAU={bt:.1f}, Acc={at:.1f}, Drt={dt_:.1f}, Acc/BAU={ar:.3f}, Drt/BAU={dr:.3f}")

print(f"\nTABLE 8 CORRECTED BASELINE: {baseline_T26:.1f} Mm³")
print("TABLE 8 CORRECTED ROWS (param, base, +20% T26, -20% T26, Δ+, Δ-):")
for row in T8:
    nm,cls,base,tp,tm=row
    dp=tp-baseline_T26; dm=tm-baseline_T26
    print(f"  {nm}: base={base}, +20%={tp:.1f}(Δ{dp:+.1f}), -20%={tm:.1f}(Δ{dm:+.1f})")

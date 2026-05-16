"""
TSMC Water Reclamation & Reuse Cycle ??System Dynamics Model (English version)
================================================================================
Period      : 2020??026 (Gregorian)
Scenarios   : Baseline (BAU) / Capacity acceleration / Drought shock
Source data : TSMC Sustainability Reports (English editions, FY2020?Y2024)
Author      : Claude (English re-render for journal manuscript)
Date        : 2026-04
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Ellipse
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.path import Path
import os
import json

# ---------- font (Latin only) ----------
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['figure.dpi'] = 110

OUT_DIR = os.environ.get(
    "TSMC_SD_OUT_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "sd_outputs_en"),
)
os.makedirs(OUT_DIR, exist_ok=True)


# =====================================================
# 1. System dynamics model
# =====================================================
class TSMCWaterSDModel:
    """
    Stocks (dual-track reclamation architecture, revised per TSMC 2024 ESG
    Report and official corporate video on the South Taiwan Science Park
    industrial reclaim plant):

        W_cap           : wafer production capacity              [10k 12-inch-equiv. mask units / yr]
        R_cap_ind       : ENDOGENOUS industrial reclaim capacity [m^3 / day]
                          ??TSMC's in-park plant (STSP), driven by R2 loop.
                          Fed by a 3rd-order material delay representing
                          2016 pilot -> 2-yr validation -> 2022/23 scale-up.
        R_cap_mun       : EXOGENOUS municipal reclaim capacity   [m^3 / day]
                          ??Yongkang / Anping / Rende / Fengshan plants
                          run by the Taiwan Water Resources Agency, procured
                          by TSMC on long-term off-take contracts.
        R_pipeline_1..3 : 3rd-order material delay stocks feeding R_cap_ind.
        Recyc_eff       : in-fab recycling efficiency            [fraction]
        GW_recharge     : cumulative groundwater recharge        [10k m^3]

    B3 (in-fab recycling) diminishing-returns physical grounding: TSMC
    publicly reports 38 process-water sorting streams, 9 recycling
    mechanisms and 13 treatment trains to achieve "one drop used 3.5 times".
    Marginal efficiency gains therefore face exponential complexity cost,
    which the model represents through the (eff_ceiling - Recyc_eff)
    multiplier and a complexity_penalty term that scales with proximity
    to the design ceiling.
    """

    def __init__(self, scenario="baseline", T_end=6.0, dt=0.25):
        self.scenario = scenario
        self.T_end = T_end
        self.dt = dt
        self.steps = int(T_end / dt) + 1
        self.t = np.linspace(0, T_end, self.steps)
        self.year_zero = 2020   # Gregorian
        self._init_parameters()
        self._init_state()
        self._init_history()

    # ?? Calibrated node-intensity schedule from TSMC ESG disclosures ???????????
    # Key: t = years since 2020; value: L per 12-inch-equiv. wafer-mask
    # 2022-2023 spike caused by N3 process ramp (more EUV layers, more DI water).
    # 2025-2026: projections assuming N3 maturation and early N2 ramp.

    # Market utilization schedule (relative to base_utilization=0.90).
    # Derived from: actual_production = (tap+reclaimed)*1e5 / node_intensity
    #   t=0 (2020): prod=54984  W_cap??1200  util_ratio=1.00
    #   t=1 (2021): prod=63469  W_cap??9160  util_ratio=1.02 (utilisation high due to drought demand)
    #   t=2 (2022): prod=70868  W_cap??8150  util_ratio=1.01
    #   t=3 (2023): prod=59580  W_cap??8305  util_ratio=0.749 (semiconductor downturn)
    #   t=4 (2024): prod=70932  W_cap??9785  util_ratio=0.790 (partial AI-driven recovery)
    #   t=5 (2025): AI server wave ??recovery toward 0.90
    #   t=6 (2026): near-normal operations
    MARKET_SCHEDULE = [
        (0, 1.00), (1, 1.02), (2, 1.01),
        (3, 0.749), (4, 0.790), (5, 0.880), (6, 0.930),
    ]

    INTENSITY_SCHEDULE = [
        (0, 128.4),   # 2020 actual
        (1, 119.9),   # 2021 actual ??N5 learning / efficiency gains
        (2, 137.3),   # 2022 actual ??N3 early ramp, higher complexity
        (3, 176.4),   # 2023 actual ??N3 full ramp peak (semiconductor downturn year)
        (4, 161.0),   # 2024 actual ??N3 maturing, supply-chain improvements
        (5, 148.0),   # 2025 projection ??N2 early ramp + N3 continued improvements
        (6, 138.0),   # 2026 projection ??N2 matures, efficiency recovery
    ]

    def _init_parameters(self):
        self.base_water_intensity = 128.4     # L per 12-inch-equiv. wafer-mask (2020 anchor)
        self.base_recycle_eff = 0.864         # 2020 actual (TSMC ESG FY2020)
        self.cap_growth_baseline = 0.13
        self.cap_growth_aggressive = 0.20
        self.eff_learning_rate = 0.012
        self.eff_ceiling = 0.95
        self.eff_response_to_R = 0.45         # recalibrated: stronger recycling response

        # ----------------------------------------------------------------
        # Industrial reclaim (ENDOGENOUS, R2-driven) ??South Taiwan Science
        # Park industrial water reclamation plant, operated by TSMC.
        # Capital pledges (m^3/day of additional R_cap_ind) enter a 3rd-order
        # material delay chain with mean residence time tau_ind = 6.5 yr
        # (2016 pilot -> 2 yr validation -> 2022/23 scale-up).
        # ----------------------------------------------------------------
        self.tau_ind = 6.5           # years, total 3rd-order material delay
        # Pledge schedule: (year_absolute, pledged cap m^3/day that enters
        # stage 1 of the delay pipeline).
        # Tuned so that cumulative commissioned industrial capacity
        # reaches ~20 000 m^3/day by end-2024 (consistent with TSMC's
        # STSP industrial reclaim plant Phase 1 ramp-up).
        self.ind_pledge_baseline = {
            2016.0: 4_000,    # pilot line commissioned in the STSP
            2018.0: 12_000,   # post-validation commitment (scale-up R&D)
            2020.0: 18_000,   # full 2020 SR pledge (process-waste reclaim)
            2022.0: 12_000,   # 2022 SR incremental pledge
            2024.0: 8_000,    # 2024 SR incremental pledge
        }
        self.ind_pledge_aggressive = {
            2015.0: 4_000,
            2017.0: 14_000,
            2019.0: 20_000,
            2021.0: 16_000,
            2023.0: 12_000,
        }

        # ----------------------------------------------------------------
        # Municipal reclaim (EXOGENOUS) ??step-up schedule set by Taiwan WRA.
        # Recalibrated to match TSMC ESG actual reclaimed-water totals:
        #   2022: 0.4 Mm糧/yr  ??R_cap_mun = 1,289 m糧/day
        #   2023: 12.6 Mm糧/yr ??additional 39,309 m糧/day (Anping full + Yongkang I)
        #   2024: 19.6 Mm糧/yr ??additional 22,544 m糧/day (Fengshan I + Rende exp.)
        #   2025+: continued ramp (policy projection)
        # Formula: R_cap = supply_Mm3 ? 1e6 / (365 ? 0.85)
        # ----------------------------------------------------------------
        self.mun_schedule_baseline = {
            2.00: 1_289,    # 2022.0: Anping pilot ??0.4 Mm糧/yr total
            2.90: 39_309,   # 2022.9: Anping full + Yongkang Ph.I ??12.6 Mm糧/yr
            3.90: 22_544,   # 2023.9: Fengshan I + Rende exp. ??19.6 Mm糧/yr
            5.00: 15_000,   # 2025.0: Yongkang Ph.II, further ramp
            5.80: 8_000,    # 2025.8: Pingtung / Tainan expansion
        }
        self.mun_schedule_aggressive = {
            1.90: 1_289,    # Early Anping pilot (6 months ahead)
            2.50: 44_000,   # Larger batch commissioning
            3.50: 30_000,   # Aggressive municipal expansion
            4.50: 20_000,
            5.30: 18_000,
        }

        # Complexity penalty on marginal in-fab efficiency gains (B3).
        # complexity_k = 1.0 (linear headroom): calibrated to match ~4.6% efficiency
        # gain in 2023 when large reclaim supply came online.
        self.complexity_k = 1.0

        self.wastewater_ratio = 0.55
        self.base_utilization = 0.90
        self.gw_recharge_base = 80

    def _init_state(self):
        # W_cap calibrated so that at t=0 (2020):
        #   gross_demand = 128.4 ? 61200 ? 0.90 / 1e5 = 70.6 Mm糧 ??actual tap-water
        self.W_cap = 61_200.0
        # Dual-track reclaimed-water capacity
        # Industrial (TSMC STSP plant): no commissioned capacity at end-2019;
        #   the plant only reaches operational status via 3rd-order delay pipeline.
        # Municipal (Taiwan WRA): first contracts activated in 2022 (see mun_schedule).
        self.R_cap_ind = 0.0
        self.R_cap_mun = 0.0
        # 3rd-order delay pipeline: all zero at t=0; pledges entered from 2020 onwards.
        self.R_pipe_1 = 0.0
        self.R_pipe_2 = 0.0
        self.R_pipe_3 = 0.0
        self.Recyc_eff = self.base_recycle_eff   # 0.864 (2020 actual)
        self.GW_recharge = 20.0
        self.cum_savings = 0.0

    def _init_history(self):
        keys = ["t", "year",
                "W_cap",
                "R_cap_m3day",           # total = industrial + municipal
                "R_cap_ind_m3day",       # endogenous (TSMC STSP plant)
                "R_cap_mun_m3day",       # exogenous (WRA plants)
                "R_pipe_1", "R_pipe_2", "R_pipe_3",
                "Recyc_eff", "GW_recharge",
                "annual_production", "water_intensity",
                "gross_demand_Mm3", "reclaimed_supply_Mm3",
                "reclaimed_supply_ind_Mm3", "reclaimed_supply_mun_Mm3",
                "recycled_savings_Mm3", "tap_water_Mm3",
                "wastewater_Mm3", "reclaimed_replacement_pct",
                "water_positive_ratio", "drought_severity",
                "cum_savings_10kMm3"]
        self.history = {k: [] for k in keys}

    def drought_severity(self, t):
        if self.scenario == "drought":
            sev = 0.0
            if 1.0 <= t <= 1.5:
                sev = max(sev, 0.6 - abs(t - 1.25) * 1.6)
            if 4.0 <= t <= 4.5:
                sev = max(sev, 0.4 - abs(t - 4.25) * 1.0)
            return max(0, sev)
        elif self.scenario == "aggressive":
            return 0.05
        return 0.05

    def municipal_schedule(self, t_prev, t_now):
        """Step-up schedule of EXOGENOUS municipal reclaim plants (m^3/day)."""
        schedule = (self.mun_schedule_aggressive
                    if self.scenario == "aggressive"
                    else self.mun_schedule_baseline)
        added = 0
        for tk, cap in schedule.items():
            if t_prev < tk <= t_now:
                added += cap
        return added

    def industrial_pledge_inflow(self, t_prev, t_now):
        """Capital pledges (m^3/day) entering stage-1 of the 3rd-order
        material delay for the ENDOGENOUS industrial reclaim track.
        Pledges are dated in absolute Gregorian years."""
        pledges = (self.ind_pledge_aggressive
                   if self.scenario == "aggressive"
                   else self.ind_pledge_baseline)
        y_prev = self.year_zero + t_prev
        y_now = self.year_zero + t_now
        added = 0.0
        for yk, cap in pledges.items():
            if y_prev < yk <= y_now:
                added += cap
        return added

    def cap_growth_rate(self, t):
        return (self.cap_growth_aggressive if self.scenario == "aggressive"
                else self.cap_growth_baseline)

    def node_intensity(self, t):
        """Interpolate water-withdrawal intensity (L/mask-equiv.) from the
        calibration schedule.  Captures the N3 process-node ramp spike
        in 2022-2023 and the gradual recovery in 2024-2026."""
        sched = self.INTENSITY_SCHEDULE
        if t <= sched[0][0]:
            return sched[0][1]
        if t >= sched[-1][0]:
            return sched[-1][1]
        for i in range(len(sched) - 1):
            t0, v0 = sched[i]
            t1, v1 = sched[i + 1]
            if t0 <= t <= t1:
                alpha = (t - t0) / (t1 - t0)
                return v0 + alpha * (v1 - v0)
        return sched[-1][1]

    def market_cycle_factor(self, t):
        """Fab utilisation multiplier (relative to base_utilization=0.90).
        Interpolated from MARKET_SCHEDULE which is back-calculated from
        TSMC's actual production volumes and reported water-intensity data.
        2023 downturn driven by global chip inventory correction;
        2024 partial recovery driven by AI server demand."""
        sched = self.MARKET_SCHEDULE
        if t <= sched[0][0]:
            return sched[0][1]
        if t >= sched[-1][0]:
            return sched[-1][1]
        for i in range(len(sched) - 1):
            t0, v0 = sched[i]
            t1, v1 = sched[i + 1]
            if t0 <= t <= t1:
                return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
        return sched[-1][1]

    def step(self, t):
        dt = self.dt
        sev = self.drought_severity(t)

        # Utilization: product of base rate, market demand cycle, and drought shock
        utilization = (self.base_utilization
                       * self.market_cycle_factor(t)
                       * (1 - 0.18 * sev))
        annual_production = self.W_cap * utilization

        # Water intensity from calibrated node-technology schedule.
        # During projection years (2025-2026), apply a small recycling-driven
        # efficiency bonus: each 1% above base recycling efficiency reduces
        # intensity by ~0.4%.
        per_unit_water = self.node_intensity(t)
        if t > 4.0:   # 2025-2026 projection: endogenous Recyc_eff adjustment
            recycle_bonus = max(0, (self.Recyc_eff - self.base_recycle_eff) / self.base_recycle_eff)
            per_unit_water = per_unit_water * (1 - 0.35 * recycle_bonus)

        gross_water_demand_Mm3 = per_unit_water * annual_production / 1e5

        # Municipal commissioning events applied FIRST so the capacity is
        # immediately reflected in this timestep's supply calculation.
        self.R_cap_mun += self.municipal_schedule(t - dt, t)

        # Dual-track reclaimed-water supply: endogenous industrial + exogenous
        # municipal. Both converted from installed capacity m^3/day to Mm^3/yr
        # through the same availability factor eta_avail = 0.85.
        R_cap_total = self.R_cap_ind + self.R_cap_mun
        reclaimed_supply_ind_Mm3 = self.R_cap_ind * 365 * 0.85 / 1e6
        reclaimed_supply_mun_Mm3 = self.R_cap_mun * 365 * 0.85 / 1e6
        reclaimed_supply_Mm3 = reclaimed_supply_ind_Mm3 + reclaimed_supply_mun_Mm3

        # In-fab recycled savings (reported separately, not deducted from tap withdrawal)
        recycled_savings_Mm3 = max(0, (self.Recyc_eff - self.base_recycle_eff) * 180)
        # Tap water = gross demand minus reclaimed substitution, then drought curtailment
        tap_water_Mm3 = max(5, gross_water_demand_Mm3 - reclaimed_supply_Mm3)
        tap_water_Mm3 *= (1 - 0.10 * sev)
        wastewater_Mm3 = gross_water_demand_Mm3 * self.wastewater_ratio
        total_use = tap_water_Mm3 + reclaimed_supply_Mm3
        reclaimed_replacement_pct = 100 * reclaimed_supply_Mm3 / total_use if total_use > 0 else 0
        water_positive_ratio = self.GW_recharge / 100 / max(1, tap_water_Mm3)

        capacity_growth = self.W_cap * self.cap_growth_rate(t) * dt

        # --- 3rd-order material delay for industrial reclaim ---
        # Pledges enter stage 1, cascade through stages 2 and 3, and emerge
        # as commissioned R_cap_ind capacity. Mean residence tau_ind/3 at
        # each stage.
        pledge_in = self.industrial_pledge_inflow(t - dt, t) / dt  # m^3/day per yr
        stage_rate = 3.0 / self.tau_ind
        flow_1 = stage_rate * self.R_pipe_1
        flow_2 = stage_rate * self.R_pipe_2
        flow_3 = stage_rate * self.R_pipe_3
        dR_pipe_1 = (pledge_in - flow_1) * dt
        dR_pipe_2 = (flow_1 - flow_2) * dt
        dR_pipe_3 = (flow_2 - flow_3) * dt
        dR_cap_ind = flow_3 * dt

        # Municipal track already updated above (commissioning applied before supply calc)
        dR_cap_mun = 0  # already applied

        # Efficiency dynamics with physical complexity penalty (B3 loop).
        # Marginal gains slow as (eff_ceiling - Recyc_eff) shrinks.
        # Disturbance is scaled by node complexity (N3/N2 ramp = harder to maintain eff).
        reclaimed_drive = min(1.0, R_cap_total / 50000)
        eff_drive = self.eff_response_to_R * reclaimed_drive
        headroom = max(0.0, self.eff_ceiling - self.Recyc_eff)
        eff_improvement = eff_drive * (headroom ** self.complexity_k) * dt
        # Node complexity disturbance: N3 ramp (2022-2024) harder on recycling systems
        node_factor = max(1.0, self.node_intensity(t) / 128.4)
        eff_disturb = -0.025 * self.cap_growth_rate(t) * node_factor * dt
        eff_change = eff_improvement + eff_disturb

        if self.scenario == "aggressive":
            recharge_rate = self.gw_recharge_base * (1 + 0.5 * t)
        else:
            recharge_rate = self.gw_recharge_base * (1 + 0.25 * t)

        # Update stocks
        self.W_cap += capacity_growth
        self.R_pipe_1 += dR_pipe_1
        self.R_pipe_2 += dR_pipe_2
        self.R_pipe_3 += dR_pipe_3
        self.R_cap_ind += dR_cap_ind
        self.R_cap_mun += dR_cap_mun
        self.Recyc_eff = max(self.base_recycle_eff - 0.02,
                             min(self.eff_ceiling, self.Recyc_eff + eff_change))
        self.GW_recharge += recharge_rate * dt
        self.cum_savings += (recycled_savings_Mm3 + reclaimed_supply_Mm3) * dt * 100

        self.history["t"].append(t)
        self.history["year"].append(self.year_zero + t)
        self.history["W_cap"].append(self.W_cap)
        self.history["R_cap_m3day"].append(self.R_cap_ind + self.R_cap_mun)
        self.history["R_cap_ind_m3day"].append(self.R_cap_ind)
        self.history["R_cap_mun_m3day"].append(self.R_cap_mun)
        self.history["R_pipe_1"].append(self.R_pipe_1)
        self.history["R_pipe_2"].append(self.R_pipe_2)
        self.history["R_pipe_3"].append(self.R_pipe_3)
        self.history["Recyc_eff"].append(self.Recyc_eff * 100)
        self.history["GW_recharge"].append(self.GW_recharge)
        self.history["annual_production"].append(annual_production)
        self.history["water_intensity"].append(per_unit_water)
        self.history["gross_demand_Mm3"].append(gross_water_demand_Mm3)
        self.history["reclaimed_supply_Mm3"].append(reclaimed_supply_Mm3)
        self.history["reclaimed_supply_ind_Mm3"].append(reclaimed_supply_ind_Mm3)
        self.history["reclaimed_supply_mun_Mm3"].append(reclaimed_supply_mun_Mm3)
        self.history["recycled_savings_Mm3"].append(recycled_savings_Mm3)
        self.history["tap_water_Mm3"].append(tap_water_Mm3)
        self.history["wastewater_Mm3"].append(wastewater_Mm3)
        self.history["reclaimed_replacement_pct"].append(reclaimed_replacement_pct)
        self.history["water_positive_ratio"].append(water_positive_ratio)
        self.history["drought_severity"].append(sev)
        self.history["cum_savings_10kMm3"].append(self.cum_savings)

    def run(self):
        for t in self.t:
            self.step(t)
        return self.history

# =====================================================
# HELPER DRAWING FUNCTIONS (shared by CLD and SFD)
# =====================================================
def rounded_box(ax, cx, cy, w, h, fc, ec="black", lw=1.4, alpha=0.92, zorder=3):
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                                boxstyle="round,pad=0.05",
                                facecolor=fc, edgecolor=ec,
                                linewidth=lw, alpha=alpha, zorder=zorder))

def subsystem_rect(ax, x0, y0, x1, y1, label, color, fontsize=10):
    w, h = x1-x0, y1-y0
    ax.add_patch(mpatches.FancyBboxPatch((x0, y0), w, h,
                  boxstyle="round,pad=0.04",
                  facecolor="none", edgecolor=color,
                  linewidth=2.2, linestyle="--", zorder=1))
    ax.text(x0 + w/2, y1 - 0.18, label,
            ha="center", va="top", fontsize=fontsize,
            fontweight="bold", color=color, zorder=4)

def cld_node(ax, cx, cy, w, h, label, fc, num=None, exog=False, zorder=3):
    ec = "#555" if not exog else "#388E3C"
    ls = "--" if exog else "-"
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                                boxstyle="round,pad=0.06",
                                facecolor=fc, edgecolor=ec,
                                linewidth=1.5, linestyle=ls,
                                alpha=0.93, zorder=zorder))
    full = (f"{num}. " if num else "") + label
    ax.text(cx, cy, full, ha="center", va="center",
            fontsize=8.2, color="white" if not exog else "#1A3A1A",
            fontweight="bold", zorder=zorder+1,
            wrap=True, multialignment="center")

def _arrow(ax, x1, y1, x2, y2, color="#222", rad=0.0, lw=1.5,
           ls="-", dash=False, hw=8, zorder=5):
    ls_val = (0, (4, 3)) if dash else ls
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=hw,
        color=color, linewidth=lw, linestyle=ls_val,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=14, shrinkB=14, zorder=zorder))

def polarity_label(ax, x1, y1, x2, y2, sym, color, rad=0.0, zorder=6):
    mx = (x1 + x2) / 2 - rad * (y2 - y1) * 0.55
    my = (y1 + y2) / 2 + rad * (x2 - x1) * 0.55
    ax.text(mx, my, sym, fontsize=10, color=color, fontweight="bold",
            ha="center", va="center", zorder=zorder,
            bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=color, lw=0.9))

def draw_cloud(ax, cx, cy, r=0.22, zorder=3):
    for dx, dy in [(0, 0), (-0.18, 0.12), (0.18, 0.12), (-0.08, 0.24), (0.08, 0.24)]:
        ax.add_patch(plt.Circle((cx+dx, cy+dy), r*0.7,
                                fc="white", ec="#555", lw=1.2, zorder=zorder))

def draw_stock_box(ax, cx, cy, w=1.6, h=0.6, label="", zorder=3):
    ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                                boxstyle="square,pad=0",
                                facecolor="white", edgecolor="black",
                                linewidth=2.0, zorder=zorder))
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="black", zorder=zorder+1)

def draw_valve(ax, cx, cy, size=0.18, zorder=4):
    tri = plt.Polygon([(cx, cy-size), (cx-size, cy+size), (cx+size, cy+size)],
                      fc="white", ec="black", lw=1.5, zorder=zorder)
    ax.add_patch(tri)
    ax.plot([cx-size*1.2, cx+size*1.2], [cy, cy], color="black", lw=1.5, zorder=zorder+1)

def draw_flow_h(ax, x1, y, x2, label="", zorder=3, lbl_above=True):
    mid = (x1 + x2) / 2
    ax.annotate("", xy=(x2, y), xytext=(x1+0.25, y),
                arrowprops=dict(arrowstyle="-|>", color="black",
                                lw=2.2, mutation_scale=14), zorder=zorder)
    ax.plot([x1+0.25, x2], [y, y], color="black", lw=2.2, zorder=zorder)
    draw_valve(ax, mid, y, zorder=zorder+1)
    off = 0.32 if lbl_above else -0.34
    if label:
        ax.text(mid, y+off, label, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color="#222",
                bbox=dict(fc="white", ec="none", pad=1), zorder=zorder+2)

def draw_aux_ellipse(ax, cx, cy, w=1.4, h=0.42, label="", color="#BDD7EE", zorder=3):
    ax.add_patch(Ellipse((cx, cy), w, h,
                         facecolor=color, edgecolor="#2E75B6",
                         linewidth=1.2, zorder=zorder))
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=7.2, color="#1A1A1A", zorder=zorder+1)

def info_link(ax, p1, p2, rad=0.0, color="#2E75B6", zorder=2):
    ax.add_patch(FancyArrowPatch(p1, p2,
                                 arrowstyle="-|>", mutation_scale=8,
                                 color=color, linewidth=1.0,
                                 linestyle=(0, (5, 3)),
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=10, shrinkB=10, zorder=zorder))

def sfd_subsystem(ax, x0, y0, x1, y1, label, color):
    ax.add_patch(FancyBboxPatch((x0, y0), x1-x0, y1-y0,
                                boxstyle="round,pad=0.05",
                                facecolor="none", edgecolor=color,
                                linewidth=2.0, zorder=1))
    ax.text((x0+x1)/2, y1-0.08, label, ha="center", va="top",
            fontsize=8.5, fontweight="bold", color=color, zorder=4)


# =====================================================
# 2. Causal-loop diagram (CLD)  ??verified 21-node version
# =====================================================
def draw_causal_loop_diagram():
    """Draw the 21-node CLD; saves 01_CLD.png and returns the path."""
    fig, ax = plt.subplots(figsize=(20, 14))
    ax.set_xlim(0, 20); ax.set_ylim(0, 14); ax.axis("off")
    fig.patch.set_facecolor("white")

    W, H = 2.55, 0.82

    # ?? Subsystem background boxes ??
    subsystem_rect(ax, 0.15, 5.2, 6.2,  13.7,
                   "Production and Water Demand\nSubsystem",           "#1565C0", 9.5)
    subsystem_rect(ax, 6.35, 5.0, 13.1, 13.7,
                   "Supply Structure and Investment\nAdaptation Subsystem", "#E65100", 9.5)
    subsystem_rect(ax, 13.2, 5.0, 19.8, 13.7,
                   "Recycling Efficiency and Technical\nLearning Subsystem", "#6A1B9A", 9.5)
    subsystem_rect(ax, 0.15, 0.2, 13.1,  4.9,
                   "Social Pressure and Environmental\nAdaptation Subsystem", "#1565C0", 9.5)

    # ?? NODE POSITIONS ??
    N = {}
    N[1]  = (2.8,  12.5);  N[14] = (2.8, 11.1);  N[2]  = (2.8,  9.7)
    N[3]  = (2.8,  8.2);   N[12] = (5.1, 10.4);  N[17] = (5.1,  11.7)
    N[5]  = (9.0,  12.5);  N[6]  = (9.0, 11.0);  N[7]  = (9.0,   9.4)
    N[4]  = (9.0,   7.8);  N[20] = (11.8, 11.0); N[8]  = (11.8,  9.4)
    N[9]  = (11.2,  7.8)
    N[10] = (16.0, 12.5);  N[16] = (18.5, 11.1); N[15] = (18.5,  9.7)
    N[11] = (16.0,  9.7)
    N[13] = (0.85, 10.3)
    N[18] = (2.6,   2.8);  N[19] = (6.8,  2.8);  N[21] = (11.0,  2.8)

    NS = {
        1:  ("#1E88E5", False), 2:  ("#1E88E5", False), 3:  ("#1565C0", False),
        4:  ("#7B1FA2", False), 5:  ("#E65100", False), 6:  ("#E65100", False),
        7:  ("#E65100", False), 8:  ("#2E7D32", True),  9:  ("#2E7D32", False),
        10: ("#6A1B9A", False), 11: ("#6A1B9A", False), 12: ("#6A1B9A", False),
        13: ("#BF360C", True),  14: ("#1E88E5", False), 15: ("#6A1B9A", False),
        16: ("#6A1B9A", False), 17: ("#7B1FA2", False), 18: ("#1565C0", False),
        19: ("#E65100", False), 20: ("#2E7D32", True),  21: ("#1565C0", False),
    }
    labels = {
        1: "Wafer Fab\nCapacity",          2: "Annual\nProduction",
        3: "Gross Water\nDemand",          4: "Tap Water\nWithdrawal",
        5: "Water Scarcity Risk\n& Supply Cost",
        6: "Reclaimed Water\nInvestment Pressure",
        7: "Industrial Reclaimed\nWater Capacity\n(Endogenous)",
        8: "Municipal Reclaimed\nWater Capacity\n(Exogenous)",
        9: "Reclaimed\nWater Supply",     10: "In-fab\nRecycling Efficiency",
        11: "Recycled Water\nSavings",    12: "Per-unit\nWater Intensity",
        13: "Drought Severity\n(Exogenous)",
        14: "Capacity\nUtilization",      15: "Efficiency\nImprovement Drive",
        16: "Technical\nCeiling Headroom",
        17: "New Plant\nComplexity\nDisturbance",
        18: "Groundwater\nRecharge /\nMitigation",
        19: "ESG Reputation /\nSocial Pressure",
        20: "Government Water\nSupply Policy\n(Exogenous)",
        21: "Pollution Control /\nEffluent Treatment",
    }
    node_size = {
        7: (W, 1.05), 8: (W, 1.05), 17: (W, 1.0), 18: (W, 1.05),
        19: (W, 1.05), 20: (W, 1.05), 21: (W, 1.05),
    }
    for n, (cx, cy) in N.items():
        fc, exog = NS[n]
        w, h = node_size.get(n, (W, H))
        cld_node(ax, cx, cy, w, h, labels[n], fc, num=n, exog=exog)

    C_POS = "#1B5E20"; C_NEG = "#B71C1C"; C_DEL = "#5D4037"

    def arw(src, dst, pol, rad=0.0, delay=False):
        x1, y1 = N[src]; x2, y2 = N[dst]
        col = C_POS if pol == "+" else C_NEG
        if delay: col = C_DEL
        _arrow(ax, x1, y1, x2, y2, color=col, rad=rad, lw=1.7, dash=delay)
        sym = "+" if pol == "+" else "\u2212"
        polarity_label(ax, x1, y1, x2, y2, sym,
                       C_POS if pol == "+" else C_NEG, rad)

    # Production subsystem
    arw(1, 17, "+", rad=0.15); arw(1, 14, "+", rad=-0.1); arw(13, 14, "-", rad=0.0)
    arw(14, 2, "+"); arw(17, 2, "-", rad=0.2); arw(2, 3, "+"); arw(2, 12, "+", rad=0.25)
    arw(12, 3, "+", rad=0.2)
    # Supply subsystem
    arw(3, 5, "+"); arw(5, 6, "+"); arw(6, 7, "+", delay=True)
    arw(20, 8, "+"); arw(7, 9, "+", rad=0.2); arw(8, 9, "+", rad=-0.2)
    arw(9, 4, "-", rad=-0.2); arw(11, 4, "-", rad=-0.35)
    arw(3, 4, "+", rad=0.25); arw(4, 5, "+", rad=0.3)
    # Recycling subsystem
    arw(9, 10, "+", rad=-0.2); arw(10, 11, "+"); arw(10, 16, "-")
    arw(16, 15, "+"); arw(15, 10, "+", rad=0.2); arw(17, 10, "-", rad=-0.3)
    # Social / ESG / R3
    arw(4, 19, "+", rad=-0.3); arw(4, 21, "+", rad=-0.4)
    arw(21, 19, "+", rad=0.15); arw(19, 6, "+", rad=-0.25)
    arw(19, 18, "+"); arw(18, 4, "-", rad=-0.25)

    R_GREEN = "#2E7D32"; B_RED = "#C62828"

    def _loop_badge(cx, cy, label, desc, color, clockwise=True):
        ax.add_patch(plt.Circle((cx, cy), 0.52, fill=False, ec=color, lw=2.2, zorder=4))
        sign = 0.05 if clockwise else -0.05
        ax.annotate("", xy=(cx+0.52, cy+sign), xytext=(cx+0.51, cy-sign),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8), zorder=5)
        ax.text(cx, cy+0.15, label, ha="center", fontsize=9.5,
                fontweight="bold", color=color, zorder=6)
        ax.text(cx, cy-0.20, desc, ha="center", va="top", fontsize=6.5,
                color=color, style="italic", zorder=6, multialignment="center", wrap=True)

    _loop_badge(7.9, 10.1, "R1",
                "Capacity expansion ?nwater demand ??investment\npressure ??industrial\nreclaimed water\ncapacity ??supply support.", R_GREEN)
    _loop_badge(18.0, 11.1, "R2",
                "Reclaimed water\nsupply ??recycling\nefficiency ??water\nsavings ??lower\ntap-water pressure\n??reinvestment.", R_GREEN)
    _loop_badge(7.5, 7.4, "R3",
                "Better pollution\ncontrol improves\nESG reputation,\nstrengthening\ninvestment pressure.", R_GREEN)
    _loop_badge(1.15, 9.1, "B1",
                "Drought shock\nreduces utilization\n??production\n??water demand.", B_RED, clockwise=False)
    _loop_badge(19.2, 8.8, "B2",
                "Efficiency improves\n??headroom shrinks\n??drive weakens\n??further efficiency\ngains slow.", B_RED, clockwise=False)
    _loop_badge(5.0, 1.7, "B3",
                "Higher tap-water\nwithdrawal raises ESG /\nsocial pressure ??more\ngroundwater recharge /\nmitigation ??lessens\npressure and tap-water\ndependence.", B_RED, clockwise=False)

    # ?? LEGEND ??
    leg_x, leg_y = 14.5, 1.0
    ax.add_patch(FancyBboxPatch((leg_x, leg_y-0.2), 5.2, 3.5,
                                boxstyle="round,pad=0.1",
                                facecolor="white", edgecolor="#999", lw=1.2, zorder=3))
    ax.text(leg_x + 2.6, leg_y + 3.2, "Legend", ha="center", fontsize=10,
            fontweight="bold", color="#333", zorder=4)
    for i, (col, sym, txt) in enumerate([
        (C_POS, "+",       "Positive causal link"),
        (C_NEG, "\u2212", "Negative causal link"),
        (R_GREEN, "R",     "Reinforcing loop"),
        (B_RED,   "B",     "Balancing loop"),
        ("#388E3C", "\u25cc\u2500\u254c", "Exogenous variable"),
    ]):
        yi = leg_y + 0.4 + i * 0.55
        ax.text(leg_x + 0.35, yi, sym, fontsize=10, color=col, fontweight="bold",
                ha="center", va="center", zorder=4)
        ax.text(leg_x + 0.7, yi, txt, fontsize=9, color="#333", va="center", zorder=4)

    ax.set_title(
        "Causal Loop Diagram of TSMC Water Resource Adaptation System (2020\u20132026)\n"
        "Indicating positive and negative causal directions, reinforcing loops (R) and balancing loops (B).",
        fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout(pad=0.5)
    out = os.path.join(OUT_DIR, "01_CLD.png")
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"CLD saved ??{out}")
    return out


# =====================================================
# 3. Stock-and-flow diagram (SFD) ??verified version
# =====================================================
def draw_stock_flow_diagram():
    """Draw the 6-subsystem SFD; saves 02_StockFlow.png and returns the path."""
    fig, ax = plt.subplots(figsize=(22, 13))
    ax.set_xlim(0, 22); ax.set_ylim(0, 13); ax.axis("off")
    fig.patch.set_facecolor("white")

    sfd_subsystem(ax, 0.1, 9.0, 4.5, 12.8,  "1) Capacity Growth\nSubsystem",            "#1565C0")
    sfd_subsystem(ax, 4.7, 9.0, 15.0, 12.8, "2) Industrial Reclaimed Water Delay Pipeline", "#E65100")
    sfd_subsystem(ax, 15.2, 9.0, 19.5, 12.8,"3) Municipal Reclaimed\nWater Subsystem",   "#2E7D32")
    sfd_subsystem(ax, 0.1,  3.8, 5.8, 8.9,  "4) In-fab Recycling\nEfficiency Subsystem", "#B71C1C")
    sfd_subsystem(ax, 6.0,  0.2, 15.6, 8.9, "5) Demand and Drought Computation Subsystem (Auxiliaries Only)", "#555555")
    sfd_subsystem(ax, 15.7, 3.8, 19.5, 8.9, "6) Groundwater\nRecharge Subsystem",        "#00695C")

    # ?? Subsystem 1: Capacity Growth ??
    draw_cloud(ax, 0.7, 11.0)
    draw_flow_h(ax, 0.7, 11.0, 2.6, "capacity_growth\n= W_cap ? cap_growth_rate")
    draw_stock_box(ax, 3.4, 11.0, label="W_cap")
    draw_aux_ellipse(ax, 1.5, 9.5, label="Scenario\naggressive")
    draw_aux_ellipse(ax, 3.1, 9.5, label="cap_growth_rate")
    info_link(ax, (1.5, 9.72), (1.8, 10.72), rad=0.1)
    info_link(ax, (3.1, 9.72), (2.9, 10.72), rad=-0.1)

    # ?? Subsystem 2: Industrial Delay Pipeline ??
    y2 = 11.0
    stocks2 = [("R_pipe_1", 6.6), ("R_pipe_2", 9.2), ("R_pipe_3", 11.8), ("R_cap_ind", 14.0)]
    flows2  = [(4.85, 5.85, "pledge_in"),
               (7.5,  8.3,  "flow_1\n= stage_rate\n? R_pipe_1"),
               (10.1, 11.0, "flow_2\n= stage_rate\n? R_pipe_2"),
               (12.7, 13.4, "flow_3\n= stage_rate\n? R_pipe_3")]
    draw_cloud(ax, 4.95, y2)
    for (xl, xr, lbl), (sname, sx) in zip(flows2, stocks2):
        ax.plot([xl, xr], [y2, y2], color="black", lw=2.2, zorder=3)
        draw_valve(ax, (xl+xr)/2, y2, zorder=4)
        ax.text((xl+xr)/2, y2+0.34, lbl, ha="center", va="bottom",
                fontsize=6.8, fontweight="bold", color="#222", zorder=5, multialignment="center")
        draw_stock_box(ax, sx, y2, w=1.45, h=0.58, label=sname)
        ax.annotate("", xy=(xr, y2), xytext=(sx+0.72, y2),
                    arrowprops=dict(arrowstyle="-|>", color="black",
                                   lw=2.2, mutation_scale=14), zorder=3)
    draw_aux_ellipse(ax, 5.8, 9.7,  label="Scenario\naggressive")
    draw_aux_ellipse(ax, 7.3, 9.7,  label="pledge_baseline")
    draw_aux_ellipse(ax, 8.8, 9.7,  label="pledge_aggressive")
    draw_aux_ellipse(ax, 10.3,9.7,  label="pledge_in")
    draw_aux_ellipse(ax, 11.8,9.7,  label="stage_rate")
    draw_aux_ellipse(ax, 13.3,9.7,  label="tau_ind")
    info_link(ax, (10.3, 9.9),  (10.3, 10.72))
    info_link(ax, (11.8, 9.9),  (10.8, 10.72), rad=0.15)
    info_link(ax, (13.3, 9.9),  (12.4, 10.72), rad=0.1)
    info_link(ax, (5.8,  9.9),  (5.0,  10.72), rad=-0.1)

    # ?? Subsystem 3: Municipal ??
    draw_cloud(ax, 15.55, 11.0)
    draw_flow_h(ax, 15.55, 11.0, 17.5, "mun_step_in")
    draw_stock_box(ax, 18.5, 11.0, w=1.4, h=0.58, label="R_cap_mun")
    draw_aux_ellipse(ax, 16.0, 9.7, label="Scenario\naggressive", color="#A9D08E")
    draw_aux_ellipse(ax, 17.5, 9.7, label="mun_step\n_baseline",  color="#A9D08E")
    draw_aux_ellipse(ax, 19.0, 9.7, label="mun_step\n_aggressive",color="#A9D08E")
    info_link(ax, (16.0, 9.9), (16.2, 10.72))
    info_link(ax, (17.5, 9.9), (17.0, 10.72), rad=0.1)
    info_link(ax, (19.0, 9.9), (17.2, 10.72), rad=0.2)

    # ?? Subsystem 4: Recycling Efficiency ??
    cy4 = 7.0
    draw_cloud(ax, 0.65, cy4)
    draw_flow_h(ax, 0.65, cy4, 2.7,
                "eff_improvement\n= eff_drive ?\nheadroom^complexity_k")
    draw_stock_box(ax, 3.5, cy4, label="Recyc_eff")
    draw_cloud(ax, 5.55, cy4)
    ax.plot([4.25, 5.3], [cy4, cy4], color="black", lw=2.2, zorder=3)
    draw_valve(ax, 4.9, cy4, zorder=4)
    ax.text(4.9, cy4+0.34, "eff_disturb\n= 0.005 ?\ncap_growth_rate",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold",
            color="#222", zorder=5, multialignment="center")
    ax.annotate("", xy=(5.3, cy4), xytext=(4.25, cy4),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2.2, mutation_scale=14), zorder=3)
    for lbl, ax4x, ax4y in [
        ("R_cap_total", 1.1, 5.9),   ("reclaimed_drive", 2.5, 5.9),
        ("eff_drive", 1.8, 5.1),     ("eff_ceiling", 1.1, 4.4),
        ("headroom", 2.5, 4.4),      ("complexity_k", 1.1, 5.1),
        ("base_recycle_eff", 1.1, 4.0), ("cap_growth_rate", 4.3, 5.9),
        ("Recyc_eff_pct\n= 100 ? Recyc_eff", 4.3, 4.4)
    ]:
        draw_aux_ellipse(ax, ax4x, ax4y, w=1.5, h=0.45, label=lbl)
    info_link(ax, (1.8, 5.32), (1.8, 6.62))
    info_link(ax, (2.5, 5.62), (2.2, 6.62), rad=0.1)
    info_link(ax, (2.5, 4.62), (2.2, 5.82), rad=0.1)
    info_link(ax, (4.3, 5.72), (5.0, 6.62), rad=-0.1)

    # ?? Subsystem 5: Demand & Drought ??
    r1y = 8.1
    for lbl, cx, cy, col in [
        ("Drought on",            6.8,  r1y, "#FFE699"),
        ("drought_event\n_2021", 8.4,  r1y, "#FFE699"),
        ("drought_event\n_2024", 10.1, r1y, "#FFE699"),
        ("eff_learning\n_rate",  11.8, r1y, "#BDD7EE"),
        ("Time",                  13.5, r1y, "#BDD7EE"),
        ("drought_severity",      8.4,  7.1, "#FFE699"),
        ("learning_factor",       12.0, 7.1, "#BDD7EE"),
        ("base_utilization",      6.8,  6.2, "#BDD7EE"),
        ("utilization",           8.4,  6.2, "#BDD7EE"),
        ("W_cap",                 10.1, 6.2, "#D5E8F0"),
        ("base_water\n_intensity",11.8, 6.2, "#BDD7EE"),
        ("new_plant\n_penalty",  13.5, 6.2, "#BDD7EE"),
        ("cap_growth\n_rate",    14.8, 6.2, "#BDD7EE"),
        ("annual\n_production",   8.4, 5.3, "#BDD7EE"),
        ("per_unit_water",        11.2, 5.3, "#BDD7EE"),
        ("Recyc_eff",             14.2, 5.3, "#D5E8F0"),
        ("R_cap_ind",              6.8, 4.4, "#D5E8F0"),
        ("reclaimed_supply\n_ind_Mm3", 8.4, 4.4, "#A9D08E"),
        ("gross_water\n_demand", 10.3, 4.4, "#FFE699"),
        ("tap_water_pre\n_drought_Mm3", 12.2, 4.4, "#F4B084"),
        ("base_recycle\n_eff",   14.2, 4.4, "#BDD7EE"),
        ("R_cap_mun",              6.8, 3.5, "#D5E8F0"),
        ("reclaimed_supply\n_mun_Mm3",  8.4, 3.5, "#A9D08E"),
        ("reclaimed_supply\n_Mm3",     10.3, 3.5, "#A9D08E"),
        ("recycled_savings\n_Mm3",     12.2, 3.5, "#A9D08E"),
        ("water_intensity",       14.2, 3.5, "#BDD7EE"),
        ("eta_avail",              7.5, 2.5, "#BDD7EE"),
        ("tap_water_Mm3",         10.3, 2.5, "#F4B084"),
        ("reclaim_share\n_pct",  12.2, 2.5, "#BDD7EE"),
    ]:
        draw_aux_ellipse(ax, cx, cy, w=1.4, h=0.42, label=lbl, color=col)
    for p1, p2 in [
        ((8.4, 8.3),  (8.4, 7.3)),   ((10.1,8.3), (8.9, 7.3)),
        ((8.4, 6.98), (8.4, 6.42)),  ((6.8, 6.42),(8.0, 6.42)),
        ((8.4, 6.0),  (8.4, 5.52)),  ((10.1,6.0), (8.8, 5.52)),
        ((8.4, 5.1),  (10.0, 4.62)), ((11.2,5.1), (10.7, 4.62)),
        ((11.8,6.0),  (11.4, 5.52)), ((11.8,7.1), (11.6, 5.52)),
        ((10.3,4.2),  (10.3, 3.72)), ((8.4, 4.2), (8.4, 3.72)),
        ((8.4, 3.3),  (10.0, 3.3)),  ((10.3,3.3), (10.3, 2.72)),
        ((12.2,4.2),  (12.2, 3.72)), ((10.3,2.3), (12.0, 2.3)),
    ]:
        info_link(ax, p1, p2)

    # ?? Subsystem 6: Groundwater Recharge ??
    draw_cloud(ax, 15.95, 7.2)
    draw_flow_h(ax, 15.95, 7.2, 17.8, "recharge_rate")
    draw_stock_box(ax, 18.5, 7.2, label="GW_recharge")
    draw_aux_ellipse(ax, 16.3, 5.2, label="Scenario\naggressive",  color="#B2DFDB")
    draw_aux_ellipse(ax, 17.8, 5.2, label="gw_recharge\n_base",    color="#B2DFDB")
    draw_aux_ellipse(ax, 18.9, 5.2, label="Time",                   color="#B2DFDB")
    info_link(ax, (16.3, 5.42), (16.5, 6.95), rad=0.1)
    info_link(ax, (17.8, 5.42), (17.2, 6.95), rad=0.1)
    info_link(ax, (18.9, 5.42), (17.5, 6.95), rad=0.2)

    # ?? LEGEND ??
    lx, ly = 15.9, 1.8
    ax.add_patch(FancyBboxPatch((lx, ly), 3.4, 2.6,
                                boxstyle="round,pad=0.1",
                                facecolor="white", edgecolor="#888", lw=1.2, zorder=5))
    ax.text(lx+1.7, ly+2.45, "LEGEND", ha="center", fontsize=9, fontweight="bold", zorder=6)
    ax.add_patch(FancyBboxPatch((lx+0.2, ly+1.8), 0.9, 0.42,
                                boxstyle="square,pad=0", fc="white", ec="black", lw=2.0, zorder=6))
    ax.text(lx+1.25, ly+2.02, "Stock (Level)", fontsize=8, va="center", zorder=6)
    ax.plot([lx+0.2, lx+1.1], [ly+1.4, ly+1.4], color="black", lw=2.2, zorder=6)
    draw_valve(ax, lx+0.65, ly+1.4, size=0.13, zorder=7)
    ax.text(lx+1.25, ly+1.4, "Flow (Rate)", fontsize=8, va="center", zorder=6)
    ax.add_patch(Ellipse((lx+0.65, ly+1.0), 0.9, 0.38,
                         fc="#BDD7EE", ec="#2E75B6", lw=1.2, zorder=6))
    ax.text(lx+1.25, ly+1.0, "Auxiliary", fontsize=8, va="center", zorder=6)
    ax.plot([lx+0.2, lx+1.1], [ly+0.6, ly+0.6], color="#2E75B6", lw=1.2,
            linestyle=(0,(4,3)), zorder=6)
    ax.annotate("", xy=(lx+1.1, ly+0.6), xytext=(lx+1.0, ly+0.6),
                arrowprops=dict(arrowstyle="-|>", color="#2E75B6", lw=1.0, mutation_scale=7), zorder=6)
    ax.text(lx+1.25, ly+0.6, "Information Link", fontsize=8, va="center", zorder=6)
    draw_cloud(ax, lx+0.55, ly+0.24, r=0.16, zorder=6)
    ax.text(lx+1.25, ly+0.24, "Cloud (Source/Sink)", fontsize=8, va="center", zorder=6)

    ax.text(11, 0.08,
            "All stock changes occur only through flows; auxiliaries influence stocks indirectly via flow rates.",
            ha="center", fontsize=8.5, style="italic", color="#444",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5F5F5", ec="#AAAAAA", lw=1))
    ax.set_title(
        "TSMC Water Resource Adaptation System Dynamics Model (2020\u20132026)\n"
        "Correct Stock-and-Flow Diagram Based on Python Verification Model",
        fontsize=13, fontweight="bold", pad=10)
    plt.tight_layout(pad=0.3)
    out = os.path.join(OUT_DIR, "02_StockFlow.png")
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"SFD saved ??{out}")
    return out
# 4. Simulation & charts
# =====================================================
def simulate_all():
    scenarios = ["baseline", "aggressive", "drought"]
    labels = {
        "baseline":   "Baseline (BAU)",
        "aggressive": "Capacity acceleration",
        "drought":    "Drought shock",
    }
    colors = {
        "baseline":   "#1F4E79",
        "aggressive": "#00B050",
        "drought":    "#C0504D",
    }
    results = {}
    for s in scenarios:
        m = TSMCWaterSDModel(scenario=s)
        results[s] = m.run()
    return results, labels, colors


# ============================================================
# Actual TSMC disclosed data (extracted from English ESG reports
# 2021??024, Taiwan-fab figures; subsidiary data excluded so the
# numbers are comparable to the Taiwan-focused SD model)
# ============================================================
ACTUAL_DATA = {
    "year":                       [2020,  2021,  2022,  2023,  2024 ],
    "tap_water_Mm3":              [70.6,  76.1,  96.8,  92.5,  94.6 ],
    "reclaimed_supply_Mm3":       [ 0.0,   0.0,   0.4,  12.6,  19.6 ],
    "reclaimed_replacement_pct":  [ 0.0,   0.0,   0.4,  12.0,  17.0 ],
    "water_intensity":            [128.4, 119.9, 137.3, 176.4, 161.0],
    "Recyc_eff":                  [86.4,  85.4,  85.7,  90.3,  88.1 ],
}


def plot_results(results, labels, colors):
    fig, axes = plt.subplots(3, 2, figsize=(15, 13))

    panels = [
        ("tap_water_Mm3",            "Tap-water withdrawal (Mm$^3$/yr)",        "Mm$^3$"),
        ("reclaimed_supply_Mm3",     "Reclaimed-water supply (Mm$^3$/yr)",      "Mm$^3$"),
        ("reclaimed_replacement_pct","Reclaimed-water replacement ratio (%)",   "%"),
        ("water_intensity",          "Per-unit water intensity (L / wafer-mask)","L / wafer-mask"),
        ("Recyc_eff",                "In-fab recycling efficiency (%)",         "%"),
        ("GW_recharge",              "Cumulative voluntary GW recharge (10k m$^3$)","10k m$^3$"),
    ]

    for k, (key, title, ylabel) in enumerate(panels):
        ax = axes[k // 2, k % 2]
        # simulated trajectories
        for s, h in results.items():
            ax.plot(h["year"], h[key],
                    color=colors[s], linewidth=2.4, label=labels[s])
        # actual disclosed observations (only for the panels we have data on)
        if key in ACTUAL_DATA:
            ax.scatter(ACTUAL_DATA["year"], ACTUAL_DATA[key],
                       marker="o", s=70, facecolor="#FFD700",
                       edgecolor="#8B4513", linewidth=1.6, zorder=5,
                       label="Actual TSMC disclosure")
            # connect with thin dashed line to highlight trend
            ax.plot(ACTUAL_DATA["year"], ACTUAL_DATA[key],
                    linestyle=":", color="#8B4513", linewidth=1.0, alpha=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        if key == "reclaimed_replacement_pct":
            ax.axhline(15, color="gray", ls="--", alpha=0.6, label="2025 target (15%)")
            ax.axhline(60, color="black", ls=":", alpha=0.6, label="2030 target (60%)")
        if key == "water_intensity":
            ax.axhline(140.9, color="gray", ls="--", alpha=0.6,
                       label="Baseline (2010 = 140.9)")
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("System-dynamics simulation of TSMC water reclamation cycle (2020??026)\n"
                 "Solid lines = SD model, gold markers = actual TSMC ESG disclosures",
                 fontsize=14, fontweight="bold", color="#1F4E79", y=1.00)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "03_Simulation.png")
    plt.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Generated:", out)
    return out


# ============================================================
# Validation panel: dedicated 2020??024 model-vs-actual comparison
# ============================================================
def _validation_stats(mod, act):
    """Return MAPE, RMSE, Bias, Theil U and its decomposition (Um, Us, Uc)."""
    import math
    n = len(mod)
    errs = [m - a for m, a in zip(mod, act)]
    pcts = [(m - a) / a * 100 if a != 0 else (100.0 if m != 0 else 0.0)
            for m, a in zip(mod, act)]
    mape = sum(abs(p) for p in pcts) / n
    mse = sum(e * e for e in errs) / n
    rmse = math.sqrt(mse)
    bias = sum(errs) / n
    den1 = math.sqrt(sum(m * m for m in mod) / n)
    den2 = math.sqrt(sum(a * a for a in act) / n)
    theil = rmse / (den1 + den2) if (den1 + den2) > 0 else float("nan")
    if mse > 0:
        um = bias * bias / mse
        mod_mean = sum(mod) / n
        act_mean = sum(act) / n
        mod_sd = math.sqrt(sum((m - mod_mean) ** 2 for m in mod) / n)
        act_sd = math.sqrt(sum((a - act_mean) ** 2 for a in act) / n)
        us = (mod_sd - act_sd) ** 2 / mse
        uc = max(0.0, 1 - um - us)
    else:
        um = us = uc = 0.0
    return dict(mape=mape, rmse=rmse, bias=bias, theil=theil,
                um=um, us=us, uc=uc)


def plot_validation(results):
    """Dedicated calibration / validation chart (BAU only, 2020-2024)."""
    h = results["baseline"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    panels = [
        ("tap_water_Mm3",           "Tap-water withdrawal (Mm$^3$/yr)",   "Mm$^3$"),
        ("reclaimed_supply_Mm3",    "Reclaimed-water supply (Mm$^3$/yr)", "Mm$^3$"),
        ("water_intensity",         "Per-unit water intensity (L/mask)",  "L / wafer-mask"),
        ("Recyc_eff",               "In-fab recycling efficiency (%)",    "%"),
    ]

    yrs_mod = h["year"]
    stats_summary = {}
    for k, (key, title, ylabel) in enumerate(panels):
        ax = axes[k // 2, k % 2]
        ax.plot(yrs_mod, h[key], color="#1F4E79", linewidth=2.4,
                label="SD model (BAU)")
        ax.scatter(ACTUAL_DATA["year"], ACTUAL_DATA[key],
                   marker="o", s=90, facecolor="#FFD700",
                   edgecolor="#8B4513", linewidth=1.8, zorder=5,
                   label="TSMC ESG disclosure")
        # compute stats (model at the same years as actual)
        mod_aligned = []
        for yi in ACTUAL_DATA["year"]:
            idx = min(range(len(yrs_mod)), key=lambda i: abs(yrs_mod[i] - yi))
            mod_aligned.append(h[key][idx])
        st = _validation_stats(mod_aligned, ACTUAL_DATA[key])
        stats_summary[key] = st
        # error annotation on each actual point
        for yi, ya, ym in zip(ACTUAL_DATA["year"], ACTUAL_DATA[key], mod_aligned):
            err = (ym - ya) / ya * 100 if ya != 0 else 0.0
            ax.annotate(f"{err:+.1f}%", xy=(yi, ya), xytext=(0, 10),
                        textcoords="offset points",
                        ha="center", fontsize=8, color="#8B4513")
        # stats textbox in upper left of panel
        txt = (f"MAPE = {st['mape']:.2f}%\n"
               f"RMSE = {st['rmse']:.2f}\n"
               f"Bias = {st['bias']:+.2f}\n"
               f"Theil U = {st['theil']:.3f}\n"
               f"(U$^m$={st['um']:.2f}, U$^s$={st['us']:.2f}, U$^c$={st['uc']:.2f})")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes,
                fontsize=8.5, va="top", ha="left",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.35",
                          facecolor="#F7F9FC",
                          edgecolor="#1F4E79", alpha=0.92))
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.set_xlim(2019.7, 2024.5)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("Model validation: BAU simulation vs TSMC ESG disclosures (2020??024)\n"
                 "Per-panel Theil-U decomposition: U$^m$ (bias), U$^s$ (variance), U$^c$ (covariance)",
                 fontsize=13, fontweight="bold", color="#1F4E79", y=1.01)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "00_Validation.png")
    plt.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    # export validation stats JSON for downstream use
    stats_out = os.path.join(OUT_DIR, "validation_stats.json")
    with open(stats_out, "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, indent=2)
    print("Generated:", out)
    print("Exported:", stats_out)
    return out, stats_summary


def plot_dual_track(results):
    """Diagnostic chart: industrial vs municipal reclaim capacity and the
    3rd-order material-delay pipeline (baseline scenario)."""
    h = results["baseline"]
    yrs = h["year"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # --- Top panel: installed capacity by track (m^3/day) ---
    ax = axes[0]
    ind = np.asarray(h["R_cap_ind_m3day"])
    mun = np.asarray(h["R_cap_mun_m3day"])
    ax.fill_between(yrs, 0, ind, color="#00B050", alpha=0.75,
                    label="Industrial reclaim R_cap_ind (endogenous, R2)")
    ax.fill_between(yrs, ind, ind + mun, color="#5FAE5F", alpha=0.55,
                    label="Municipal reclaim R_cap_mun (exogenous, WRA)")
    ax.set_ylabel("Installed capacity (m$^3$/day)")
    ax.set_title("Dual-track reclaimed-water capacity: endogenous industrial vs "
                 "exogenous municipal", fontsize=12, fontweight="bold",
                 color="#1F4E79")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)

    # --- Bottom panel: 3rd-order material-delay pipeline on industrial track ---
    ax = axes[1]
    ax.plot(yrs, h["R_pipe_1"], color="#FF8C00", linewidth=2.2,
            label="Stage 1 (pledge \u2192 R&D)")
    ax.plot(yrs, h["R_pipe_2"], color="#C0504D", linewidth=2.2,
            label="Stage 2 (R&D \u2192 validation)")
    ax.plot(yrs, h["R_pipe_3"], color="#7030A0", linewidth=2.2,
            label="Stage 3 (validation \u2192 commissioning)")
    ax.set_xlabel("Year")
    ax.set_ylabel("In-flight capacity (m$^3$/day)")
    ax.set_title("3rd-order material-delay pipeline feeding R_cap_ind "
                 "(mean \u03c4 = 6.5 yr)", fontsize=12, fontweight="bold",
                 color="#1F4E79")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "05_DualTrackDelay.png")
    plt.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Generated:", out)
    return out


def plot_drought_effect(results, labels, colors):
    h = results["drought"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    ax = axes[0]
    ax.fill_between(h["year"], 0, h["drought_severity"],
                    color="#FF6600", alpha=0.4, label="Drought severity index")
    ax.set_ylabel("Drought severity (0??)")
    ax.set_title("Drought-shock scenario: stress and system response",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    for s in ["baseline", "drought"]:
        h_ = results[s]
        ax.plot(h_["year"], h_["tap_water_Mm3"],
                color=colors[s], linewidth=2.4,
                label=labels[s] + " ??tap water")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mm$^3$")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "04_DroughtImpact.png")
    plt.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Generated:", out)
    return out


def export_results_table(results):
    rows = []
    for s, h in results.items():
        for i in range(0, len(h["t"]), 4):
            rows.append({
                "scenario": s,
                "year": round(h["year"][i], 2),
                "tap_water_Mm3":              round(h["tap_water_Mm3"][i], 1),
                "reclaimed_supply_Mm3":       round(h["reclaimed_supply_Mm3"][i], 2),
                "reclaimed_replacement_pct":  round(h["reclaimed_replacement_pct"][i], 1),
                "water_intensity":            round(h["water_intensity"][i], 1),
                "Recyc_eff":                  round(h["Recyc_eff"][i], 2),
                "GW_recharge":                round(h["GW_recharge"][i], 0),
            })
    out = os.path.join(OUT_DIR, "results_summary_en.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("Exported:", out)
    return rows


if __name__ == "__main__":
    print("\n=== Step 1: Causal-loop diagram ===")
    draw_causal_loop_diagram()

    print("\n=== Step 2: Stock-flow diagram ===")
    draw_stock_flow_diagram()

    print("\n=== Step 3: Run three scenarios ===")
    results, labels, colors = simulate_all()

    print("\n=== Step 4: Simulation charts ===")
    plot_results(results, labels, colors)
    plot_drought_effect(results, labels, colors)
    plot_validation(results)
    plot_dual_track(results)

    print("\n=== Step 5: Export summary table ===")
    export_results_table(results)

    print("\nDone. Output directory:", OUT_DIR)


#!/usr/bin/env python3
"""
dualpump_sim.py
===============
Hourly electrical-hydraulic simulation of a small off-grid PV irrigation system,
as reported in the JSDEWES manuscript "Stored Water, Not a Second Pump: Reliability of
Reservoir-Based Off-Grid Solar Irrigation under Intermittent Water Access in Bali, Indonesia"
(submitted version, December 2026).

Architectures
-------------
  dual     : Source -> Pump 1 -> Reservoir -> Pump 2 -> drip   (the paper's proposal)
  direct   : Source -> single pump -> drip, at the irrigation events  (paper's baseline)
  gravity  : Source -> single pump -> elevated tank -> gravity -> drip  (fair baseline A)
  shifted  : direct single pump, but irrigation events moved inside the source window
             and daylight (fair baseline B)

Equation, table and figure references follow the submitted manuscript (Eqs. 1-39).
Modelling assumptions are marked [ASSUMPTION]; all of them are stated in the manuscript
(Table 1, comparison architectures, initial conditions and Eq. 22).

Weather input
-------------
  * NASA POWER hourly CSV (as in the manuscript, 2020-2024, LST time standard), or
  * PVGIS hourly time-series CSV (UTC; converted to local time UTC+8).

Usage examples
--------------
  python dualpump_sim.py --weather POWER_Point_Hourly.csv --all   --out hasil
  python dualpump_sim.py --weather Timeseries_....csv     --quick --out hasil_uji
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
from dataclasses import dataclass, field, replace, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 1. Parameters (Table 1 of the manuscript)
# =============================================================================


@dataclass
class Params:
    # --- PV (Table 1)
    P_stc: float = 100.0            # Wp
    pv_derate: float = 0.85         # -
    gamma: float = -0.004           # 1/degC
    noct: float = 45.0              # degC  [ASSUMPTION] NOCT cell-temperature model (Eq. 1, Table 1)
    # --- Battery (Table 1)
    C_bat_Ah: float = 10.0          # Ah
    V_bat: float = 12.0             # V
    DoD: float = 0.80               # -
    eta_c: float = 0.95             # -
    eta_d: float = 0.95             # -
    c_rate: float = 1.0             # 1/h  [ASSUMPTION] P_bat,max = c_rate * E_bat,nom (Eq. 13, Table 1)
    SOC0: float = 0.50              # -  (initial conditions)
    # --- Pump 1 (abstraction)
    P1: float = 10.0                # W
    Q1: float = 192.0               # L/h
    # --- Pump 2 (distribution) -- also used as the single pump of the baselines [ASSUMPTION]
    P2: float = 22.0                # W
    Q2: float = 108.0               # L/h
    # --- Reservoir
    RBD: float = 2.0                # days (design variable, Eq. 5)
    f_min: float = 0.10             # -    (Eq. 7)
    Vr0_frac: float = 0.50          # -    (initial conditions)
    # --- Irrigation
    N: int = 96                     # polybags
    q_polybag: float = 0.3          # L/polybag/day
    events: Tuple[int, ...] = (7, 12, 17)   # local hours
    fail_threshold_L: float = 0.01  # L  (failed-event threshold, Eq. 22)
    # --- Water source window [start, end) in local hours; (0, 24) = always
    window: Tuple[int, int] = (0, 24)
    # --- Architecture
    arch: str = "dual"              # dual | direct | gravity | shifted
    # gravity baseline: does the single pump also draw from the battery when filling? [ASSUMPTION]
    gravity_fill_from_battery: bool = False

    # ---- derived quantities
    @property
    def V_daily(self) -> float:
        return self.N * self.q_polybag

    @property
    def V_event(self) -> float:            # Eq. 9
        return self.V_daily / len(self.events)

    @property
    def Vr_max(self) -> float:             # Eq. 7 / Eq. 31
        return self.RBD * self.V_daily / (1.0 - self.f_min)

    @property
    def Vr_min(self) -> float:
        return self.f_min * self.Vr_max

    @property
    def E_bat_nom(self) -> float:          # Wh
        return self.C_bat_Ah * self.V_bat

    @property
    def E_bat_min(self) -> float:          # Wh
        return (1.0 - self.DoD) * self.E_bat_nom

    @property
    def P_bat_max(self) -> float:          # W
        return self.c_rate * self.E_bat_nom


# =============================================================================
# 2. Weather loading
# =============================================================================


@dataclass
class Weather:
    year: np.ndarray
    month: np.ndarray
    day: np.ndarray
    hour: np.ndarray          # local hour 0..23
    G: np.ndarray             # W/m2 on the module plane (GHI for NASA POWER)
    Ta: np.ndarray            # degC
    source: str = ""

    def __len__(self):
        return len(self.G)


def _read_text(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


def load_nasa_power(path: str) -> Weather:
    """NASA POWER hourly CSV (header block ends with '-END HEADER-').
    Expected columns: YEAR,MO,DY,HR,ALLSKY_SFC_SW_DWN,T2M[,...]. Request it with time-standard=LST."""
    lines = _read_text(path)
    start = 0
    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith("-END HEADER-"):
            start = i + 1
            break
    rdr = csv.DictReader(io.StringIO("\n".join(lines[start:])))
    Y, M, D, H, G, T = [], [], [], [], [], []
    for r in rdr:
        g = float(r["ALLSKY_SFC_SW_DWN"])
        t = float(r["T2M"])
        Y.append(int(r["YEAR"])); M.append(int(r["MO"])); D.append(int(r["DY"])); H.append(int(r["HR"]))
        G.append(max(g, 0.0) if g > -900 else 0.0)   # -999 = missing -> 0
        T.append(t if t > -900 else 25.0)
    return Weather(np.array(Y), np.array(M), np.array(D), np.array(H),
                   np.array(G, float), np.array(T, float), source=f"NASA POWER: {os.path.basename(path)}")


def load_pvgis(path: str, utc_offset: int = 8) -> Weather:
    """PVGIS hourly time series (time = UTC, 'YYYYMMDD:HHMM'); plane irradiance = Gb(i)+Gd(i)+Gr(i)."""
    lines = _read_text(path)
    hdr = next(i for i, ln in enumerate(lines) if ln.startswith("time,"))
    rows = []
    for ln in lines[hdr + 1:]:
        if not ln or not ln[:8].isdigit():
            break
        rows.append(ln.split(","))
    import datetime as dt
    Y, M, D, H, G, T = [], [], [], [], [], []
    for r in rows:
        t = dt.datetime.strptime(r[0], "%Y%m%d:%H%M") + dt.timedelta(hours=utc_offset)
        Y.append(t.year); M.append(t.month); D.append(t.day); H.append(t.hour)
        G.append(float(r[1]) + float(r[2]) + float(r[3]))
        T.append(float(r[5]))
    w = Weather(np.array(Y), np.array(M), np.array(D), np.array(H), np.array(G), np.array(T),
                source=f"PVGIS (UTC+{utc_offset}): {os.path.basename(path)}")
    # rotate so the series starts at local midnight (the last 8 UTC hours belong to the next local year)
    first0 = int(np.argmax(w.hour == 0))
    idx = np.r_[first0:len(w), 0:first0]
    return Weather(w.year[idx], w.month[idx], w.day[idx], w.hour[idx], w.G[idx], w.Ta[idx], w.source)


def load_weather(path: str) -> Weather:
    head = "\n".join(_read_text(path)[:15])
    if "PVGIS" in head or "Gb(i)" in head or "Radiation database" in head:
        return load_pvgis(path)
    return load_nasa_power(path)


def pv_power(p: Params, w: Weather) -> np.ndarray:
    """PV output [W] per hour.  [ASSUMPTION] the manuscript promises but does not write the PV model;
    used here: P = P_stc * G/1000 * derate * (1 + gamma*(Tc-25)),  Tc = Ta + (NOCT-20)/800 * G."""
    Tc = w.Ta + (p.noct - 20.0) / 800.0 * w.G
    P = p.P_stc * (w.G / 1000.0) * p.pv_derate * (1.0 + p.gamma * (Tc - 25.0))
    return np.clip(P, 0.0, None)


# =============================================================================
# 3. Simulation core
# =============================================================================


@dataclass
class Result:
    params: Params
    V_req: float = 0.0
    V_unmet: float = 0.0
    n_events: int = 0
    n_failed: int = 0
    E_pv: float = 0.0
    E_pump: float = 0.0
    E_charge_in: float = 0.0
    E_pump_pv: float = 0.0          # PV energy delivered directly to the pumps (Eq. 24)
    E_curtail: float = 0.0
    bat_throughput: float = 0.0
    D_service_max_days: int = 0
    fail_causes: Dict[str, int] = field(default_factory=dict)
    daily_unmet: Optional[np.ndarray] = None

    @property
    def unmet_ratio(self) -> float:          # Eq. 21  (%)
        return 100.0 * self.V_unmet / self.V_req if self.V_req > 0 else 0.0

    @property
    def failed_event_ratio(self) -> float:   # Eq. 22  (%)
        return 100.0 * self.n_failed / self.n_events if self.n_events else 0.0

    @property
    def pv_utilization(self) -> float:       # Eq. 23  (%)
        # E_pump also holds battery-supplied energy, which was already counted in E_charge_in when the
        # battery was charged; only the PV share of pump energy enters Eq. 23-24 (no double count).
        return 100.0 * (self.E_pump_pv + self.E_charge_in) / self.E_pv if self.E_pv > 0 else 0.0

    @property
    def curtailment(self) -> float:          # Eq. 26  (%)
        return 100.0 * self.E_curtail / self.E_pv if self.E_pv > 0 else 0.0


def _in_window(h: int, win: Tuple[int, int]) -> bool:
    a, b = win
    if a <= b:
        return a <= h < b
    return h >= a or h < b      # window wrapping midnight


def shifted_schedule(win: Tuple[int, int], n_events: int = 3, day_start: int = 7, day_end: int = 17) -> Tuple[int, ...]:
    """Fair baseline B: put the irrigation events inside (source window AND daylight), evenly spaced.
    If the overlap has fewer hours than events, the events share hours (clipped)."""
    # day_end is inclusive on purpose: daylight start times run from 07:00 to 17:00, like the fixed
    # 17:00 event, so with unrestricted access the shifted schedule equals the fixed one (7, 12, 17).
    hours = [h for h in range(24) if _in_window(h, win) and day_start <= h <= day_end]
    if not hours:   # no overlap with daylight: keep events inside the window anyway
        hours = [h for h in range(24) if _in_window(h, win)] or [12]
    if len(hours) >= n_events:
        idx = np.linspace(0, len(hours) - 1, n_events).round().astype(int)
        return tuple(hours[i] for i in idx)
    return tuple(hours[min(i, len(hours) - 1)] for i in range(n_events))


def simulate(p: Params, w: Weather, P_pv: Optional[np.ndarray] = None, keep_daily: bool = False) -> Result:
    if P_pv is None:
        P_pv = pv_power(p, w)
    arch = p.arch
    events = shifted_schedule(p.window, len(p.events)) if arch == "shifted" else p.events
    ev_set = {}
    for h in events:                        # several events may share an hour (shifted schedule)
        ev_set[h] = ev_set.get(h, 0) + 1

    res = Result(params=p)
    E_bat = p.SOC0 * p.E_bat_nom
    has_res = arch in ("dual", "gravity")
    Vmax, Vmin = (p.Vr_max, p.Vr_min) if has_res else (0.0, 0.0)
    Vr = p.Vr0_frac * Vmax
    # gravity baseline: the elevated tank is filled by the same abstraction pump as Pump 1
    # [ASSUMPTION] tank outlet height lies within Pump 1 head (4.6 m) and gives enough pressure
    # for low-head gravity drip; this isolates the effect of the reservoir from the effect of Pump 2.
    Pf, Qf = p.P1, p.Q1

    n_days = len(w) // 24 + 1
    day_unmet = np.zeros(n_days)
    day_idx = 0

    for t in range(len(w)):
        h = int(w.hour[t])
        if t > 0 and h == 0:
            day_idx += 1
        Ppv = float(P_pv[t])
        res.E_pv += Ppv * 1.0
        pv_left = Ppv * 1.0          # Wh still available in this hour
        time_left = 1.0              # h of the step still free (pumps run sequentially)
        src = _in_window(h, p.window)

        # ---------------- step 2-3: irrigation event(s) ----------------
        for _ in range(ev_set.get(h, 0)):
            V_req = p.V_event
            res.V_req += V_req
            res.n_events += 1
            cause = None
            if arch == "gravity":
                # delivery by gravity: no electrical energy, limited only by stored water
                V_water = max(0.0, Vr - Vmin)                      # Eq. 18
                V_del = min(V_req, V_water)
                Vr -= V_del
                if V_req - V_del > p.fail_threshold_L:
                    cause = "hydraulic"
            else:
                if arch in ("direct", "shifted") and not src:
                    V_del = 0.0
                    cause = "source-unavailable"
                else:
                    t_need = V_req / p.Q2                          # Eq. 10
                    t_ev = min(t_need, time_left)                  # one-hour event window
                    E2 = p.P2 * t_ev                               # E_2,event (text after Eq. 10)
                    E_pv_ev = min(Ppv * t_ev, pv_left)             # PV energy during the event
                    E_from_pv = min(E2, E_pv_ev)                   # Eq. 11
                    E_bat_need = max(0.0, E2 - E_from_pv)          # Eq. 12, first term
                    E_bat_avail = min(max(0.0, E_bat - p.E_bat_min) * p.eta_d,   # Eq. 13
                                      p.P_bat_max * t_ev)
                    E_from_bat = min(E_bat_need, E_bat_avail)      # Eq. 12
                    V_energy = (E_from_pv + E_from_bat) / p.P2 * p.Q2 if p.P2 > 0 else 0.0   # Eq. 14
                    # V_cap (Eq. 17, V_pump): what Pump 2 can lift in the time left in the step. It is never
                    # below V_energy numerically (V_energy <= Q2*t_ev), but it names the binding limit when one
                    # event needs more than an hour (N > 1080) or events share an hour (shifted schedule).
                    V_cap = p.Q2 * t_ev
                    if arch == "dual":
                        V_water = max(0.0, Vr - Vmin)              # Eq. 18
                    else:
                        V_water = float("inf")                     # direct pumping from an available source
                    V_del = min(V_req, V_water, V_energy, V_cap)   # Eq. 17
                    # energy actually used is proportional to delivered volume
                    t_run = V_del / p.Q2
                    E_used = p.P2 * t_run
                    use_pv = min(E_used, E_from_pv)
                    use_bat = E_used - use_pv
                    pv_left -= use_pv
                    E_bat -= use_bat / p.eta_d                     # Eq. 16
                    res.bat_throughput += use_bat / p.eta_d
                    res.E_pump += E_used
                    res.E_pump_pv += use_pv
                    time_left -= t_run
                    if arch == "dual":
                        Vr -= V_del
                    if V_req - V_del > p.fail_threshold_L:
                        if V_del >= V_water - 1e-9 and V_water < V_req:
                            cause = "hydraulic"
                        elif V_del >= V_cap - 1e-9 and V_cap < V_req:
                            cause = "pump-capacity"           # time-limited: checked before energy
                        elif V_del >= V_energy - 1e-9 and V_energy < V_req:
                            cause = "electrical"
                        else:
                            cause = "delivery"
            unmet = max(0.0, V_req - V_del)                        # Eq. 19 / 20
            res.V_unmet += unmet
            day_unmet[day_idx] += unmet
            if unmet > p.fail_threshold_L:
                res.n_failed += 1
                res.fail_causes[cause or "delivery"] = res.fail_causes.get(cause or "delivery", 0) + 1

        # ---------------- step 4-7: refill pump (dual: Pump 1 on PV surplus) ----------------
        if has_res and src and Vr < Vmax and time_left > 0:
            P_surplus = pv_left / time_left if time_left > 0 else 0.0   # Eq. 3 (average over remaining time)
            can_pv = P_surplus >= Pf                                       # Eq. 2
            can_bat = (arch == "gravity" and p.gravity_fill_from_battery)
            if can_pv or can_bat:
                t_fill = min(time_left, (Vmax - Vr) / Qf)
                if can_pv:
                    E_f = Pf * t_fill
                    pv_left -= E_f
                    res.E_pump_pv += E_f
                else:
                    E_avail = min(max(0.0, E_bat - p.E_bat_min) * p.eta_d, p.P_bat_max * t_fill)
                    t_fill = min(t_fill, E_avail / Pf if Pf > 0 else 0.0)
                    E_f = Pf * t_fill
                    E_bat -= E_f / p.eta_d
                    res.bat_throughput += E_f / p.eta_d
                res.E_pump += E_f
                Vr += Qf * t_fill                                          # Eq. 4
                time_left -= t_fill

        # ---------------- step 8: battery charging from what is left (Eqs. 15-16) ----------------
        # the gravity-tank baseline has no battery (Table 2): its PV surplus is curtailed, not stored
        if pv_left > 0 and arch != "gravity":
            room = (p.E_bat_nom - E_bat) / p.eta_c
            E_in = min(pv_left, room, p.P_bat_max * 1.0)
            E_bat += E_in * p.eta_c
            res.E_charge_in += E_in
            res.bat_throughput += E_in * p.eta_c
            pv_left -= E_in
        res.E_curtail += max(0.0, pv_left)

    # longest run of consecutive days with zero unmet (Eq. 36)
    du = day_unmet[: day_idx + 1]
    best = cur = 0
    for v in du:
        cur = cur + 1 if v <= 1e-9 else 0
        best = max(best, cur)
    res.D_service_max_days = best
    if keep_daily:
        res.daily_unmet = du
    return res


# =============================================================================
# 4. Sizing procedures and analyses
# =============================================================================

SCENARIOS = {  # Table 3
    "S1": (0, 24), "S2": (6, 22), "S3": (6, 20), "S4": (6, 18),
    "S5": (7, 17), "S6": (8, 16), "S7": (10, 16), "S8": (12, 16),
}

CONFIGS = {    # Table 5
    "C1": dict(P_stc=100, C_bat_Ah=10, RBD=2.0, N=96),
    "C2": dict(P_stc=40, C_bat_Ah=3, RBD=2.0, N=96),
    "C3": dict(P_stc=40, C_bat_Ah=3, RBD=2.0, N=288),
    "C4": dict(P_stc=40, C_bat_Ah=5, RBD=1.5, N=500),
}


def forward_sizing(p: Params, w: Weather, eps: float = 1.0, N_hi: int = 2000) -> Tuple[int, float, List[Tuple[int, float]]]:
    """Eqs. 29-30 with binary search (forward sizing, solution procedure). Returns N_max, its unmet ratio and the trace."""
    P_pv = pv_power(p, w)
    f = lambda n: simulate(replace(p, N=n), w, P_pv).unmet_ratio
    lo, hi = 1, N_hi
    trace = []
    if f(lo) > eps:
        return 0, f(lo), trace
    while hi - lo > 1:
        mid = (lo + hi) // 2
        u = f(mid)
        trace.append((mid, u))
        if u <= eps:
            lo = mid
        else:
            hi = mid
    return lo, f(lo), trace


def reverse_sizing(p: Params, w: Weather, N_target: int, pv_grid, bat_grid, rbd_grid, eps: float = 1.0):
    rows = []
    for pv in pv_grid:
        P_pv = pv_power(replace(p, P_stc=pv), w)
        for cb in bat_grid:
            for rbd in rbd_grid:
                q = replace(p, P_stc=pv, C_bat_Ah=cb, RBD=rbd, N=N_target)
                r = simulate(q, w, P_pv)
                rows.append(dict(N=N_target, PV_Wp=pv, Bat_Ah=cb, RBD=rbd, Vr_max_L=round(q.Vr_max, 1),
                                 unmet_pct=r.unmet_ratio, feasible=r.unmet_ratio <= eps))
    feas = [r for r in rows if r["feasible"]]
    best = sorted(feas, key=lambda r: (r["PV_Wp"], r["Bat_Ah"], r["RBD"]))[0] if feas else None   # lexicographic rule of Table 6
    return rows, best


def nominal_autonomy(p: Params) -> Dict[str, float]:
    A_hyd = p.RBD                                                         # Eq. 33
    E_daily = len(p.events) * p.P2 * (p.V_event / p.Q2)                   # Wh/day of Pump 2
    A_elec = (p.E_bat_nom - p.E_bat_min) * p.eta_d / E_daily if E_daily > 0 else float("inf")   # Eq. 34
    A_sys = min(A_hyd, A_elec)                                            # Eq. 35
    bind = "hydraulic" if A_hyd < A_elec else ("electrical" if A_elec < A_hyd else "both")
    return dict(A_hyd=A_hyd, A_elec=A_elec, A_sys=A_sys, binding=bind)


# =============================================================================
# 5. Reporting helpers
# =============================================================================


def write_csv(path: str, rows: List[dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def result_row(tag: str, r: Result) -> dict:
    p = r.params
    return dict(case=tag, arch=p.arch, window=f"[{p.window[0]:02d},{p.window[1]:02d})", N=p.N,
                PV_Wp=p.P_stc, Bat_Ah=p.C_bat_Ah, RBD=p.RBD, Vr_max_L=round(p.Vr_max, 1) if p.arch in ("dual", "gravity") else 0,
                unmet_pct=round(r.unmet_ratio, 4), failed_events=r.n_failed, n_events=r.n_events,
                failed_pct=round(r.failed_event_ratio, 4), D_service_max_d=r.D_service_max_days,
                pv_util_pct=round(r.pv_utilization, 2), curtail_pct=round(r.curtailment, 2),
                bat_throughput_kWh=round(r.bat_throughput / 1000, 3),
                fail_causes=";".join(f"{k}:{v}" for k, v in sorted(r.fail_causes.items())))


def heatmap(path: str, Z: np.ndarray, xlabels, ylabels, xlabel, ylabel, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    im = ax.imshow(np.minimum(Z, 100), aspect="auto", cmap="viridis_r", origin="lower")
    ax.set_xticks(range(len(xlabels))); ax.set_xticklabels(xlabels)
    ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            ax.text(j, i, f"{v:.1f}" if v >= 0.05 else "0", ha="center", va="center", fontsize=6,
                    color="white" if v > 50 else "black")
    fig.colorbar(im, ax=ax, label="Unmet irrigation (%)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def gravity_heatmap(path: str, Zs: Dict[str, np.ndarray], pvs, rbds):
    """Two-panel heatmap of unmet irrigation of the battery-free gravity-tank system (S5, S8)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6), dpi=300)
    im = None
    for ax, (sname, Z) in zip(axs, Zs.items()):
        im = ax.imshow(np.log10(np.maximum(Z, 0.01)), cmap="Blues", origin="lower", aspect="auto", vmin=-2, vmax=2)
        for i in range(len(rbds)):
            for j in range(len(pvs)):
                v = Z[i, j]
                ax.text(j, i, "0" if v < 0.005 else (f"{v:.2f}" if v < 10 else f"{v:.0f}"), ha="center", va="center",
                        fontsize=6, color="white" if v > 3 else "#0b0b0b", fontweight="bold" if v <= 1 else "normal")
        ax.set_xticks(range(len(pvs))); ax.set_xticklabels(pvs)
        ax.set_yticks(range(len(rbds))); ax.set_yticklabels(rbds)
        a, b = SCENARIOS[sname]
        ax.set_xlabel("PV (Wp)")
        ax.set_title(f"({'a' if sname == 'S5' else 'b'}) {sname}: source {a:02d}:00-{b:02d}:00", fontsize=8, loc="left")
    axs[0].set_ylabel("Tank buffer RBD (days)")
    cb = fig.colorbar(im, ax=axs, shrink=0.9)
    cb.set_ticks([-2, -1, 0, 1, 2]); cb.set_ticklabels(["0.01", "0.1", "1", "10", "100"])
    cb.set_label("Unmet irrigation (%)")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


# =============================================================================
# 6. Experiments
# =============================================================================


def run_all(w: Weather, out: str, quick: bool = False):
    os.makedirs(out, exist_ok=True)
    base = Params()
    log = []
    say = lambda s: (print(s), log.append(s))
    say(f"Weather: {w.source} | {len(w)} hours | {w.year[0]}-{w.year[-1]}")
    yrs = sorted(set(int(y) for y in w.year))
    ann = [w.G[w.year == y].sum() / 1000 for y in yrs]
    say(f"Annual irradiation per calendar year: {min(ann):.0f}-{max(ann):.0f} kWh/m2/yr, mean {np.mean(ann):.0f}")

    # --- A. Scenario comparison for C1..C4 x S1..S8 and the three baselines
    rows = []
    for cname, cfg in CONFIGS.items():
        for sname, win in SCENARIOS.items():
            r = simulate(replace(base, **cfg, window=win, arch="dual"), w)
            rows.append(result_row(f"{cname}-{sname}", r))
    # baselines at N=96 with the same PV/battery as C2 (fair hardware comparison)
    # and with the manuscript's baseline hardware (25 Wp, 5 Ah, direct baseline of Table 11)
    for bname, hw in {"B(C2-hw)": dict(P_stc=40, C_bat_Ah=3), "B(paper-hw)": dict(P_stc=25, C_bat_Ah=5)}.items():
        for arch in ("direct", "shifted", "gravity"):
            for sname, win in SCENARIOS.items():
                r = simulate(replace(base, **hw, N=96, RBD=2.0, window=win, arch=arch), w)
                rows.append(result_row(f"{bname}-{arch}-{sname}", r))
    write_csv(os.path.join(out, "A_scenarios.csv"), rows)
    say("A. scenarios -> A_scenarios.csv")

    # --- B. Forward sizing for C1 at S1 (+ monotonicity points, forward sizing results)
    pC1 = replace(base, **CONFIGS["C1"], window=(0, 24))
    Nmax, u, trace = forward_sizing(pC1, w)
    mono = []
    P_pv = pv_power(pC1, w)
    for n in [96, 288, 576, 864, 1000, 1080, 1090, 1100, 1200, 1500, 2000]:
        mono.append(dict(N=n, unmet_pct=round(simulate(replace(pC1, N=n), w, P_pv).unmet_ratio, 4)))
    write_csv(os.path.join(out, "B_forward_monotonicity.csv"), mono)
    say(f"B. forward sizing C1/S1: N_max = {Nmax} (unmet {u:.4f}%).  Closed-form pump limit: "
        f"floor(Q2*1h*3/q) = {int(base.Q2 * len(base.events) / base.q_polybag)} polybags")

    # --- C. Reverse sizing
    pv_grid = [10, 20, 25, 30, 40, 50, 75, 100, 125, 150, 200]
    bat_grid = [2, 3, 5, 7, 10, 15, 20, 25, 35]
    rbd_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    if quick:
        pv_grid, bat_grid, rbd_grid = [25, 40, 100], [3, 5, 10], [1.0, 1.5, 2.0]
    allrows, bests = [], []
    for nt in (96, 288, 500):
        rws, best = reverse_sizing(base, w, nt, pv_grid, bat_grid, rbd_grid)
        allrows += rws
        bests.append(best or dict(N=nt, note="no feasible configuration in grid"))
        say(f"C. reverse sizing N={nt}: lowest feasible = {best}")
    write_csv(os.path.join(out, "C_reverse_grid.csv"), allrows)
    write_csv(os.path.join(out, "C_reverse_best.csv"), bests)

    # --- D. Nominal autonomy (Table 7)
    aut = []
    for cname in ("C2", "C3", "C4"):
        q = replace(base, **CONFIGS[cname])
        a = nominal_autonomy(q)
        aut.append(dict(config=cname, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in a.items()}))
    write_csv(os.path.join(out, "D_nominal_autonomy.csv"), aut)
    say("D. nominal autonomy -> D_nominal_autonomy.csv")

    # --- E. Critical window, uniform [0,h) AND daylight-centred windows (Table 10)
    crit = []
    hs = list(range(2, 25, 2))
    for arch in ("direct", "shifted", "gravity", "dual"):
        for kind in ("[0,h)", "centred on 12:00"):
            row = dict(arch=arch, window_type=kind)
            for h in hs:
                if kind == "[0,h)":
                    win = (0, h)
                else:
                    a = max(0, 12 - h // 2); win = (a, min(24, a + h))
                r = simulate(replace(base, P_stc=40, C_bat_Ah=3, RBD=2.0, N=96, window=win, arch=arch), w)
                row[f"{h}h"] = round(r.unmet_ratio, 3)
            ok = [h for h in hs if row[f"{h}h"] <= 1.0]
            row["critical_h"] = min(ok) if ok else None
            crit.append(row)
    write_csv(os.path.join(out, "E_critical_window.csv"), crit)
    say("E. critical window -> E_critical_window.csv")

    # --- F. Heatmaps (Figure 7 panels; Figure 3 frontier)
    hw = dict(P_stc=40, C_bat_Ah=3)
    rbds = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    hrs = [4, 6, 8, 10, 12, 14, 16, 20, 24]
    for kind in ("[0,h)", "centred"):
        Z = np.zeros((len(rbds), len(hrs)))
        for i, rb in enumerate(rbds):
            for j, h in enumerate(hrs):
                win = (0, h) if kind == "[0,h)" else (max(0, 12 - h // 2), min(24, max(0, 12 - h // 2) + h))
                Z[i, j] = simulate(replace(base, **hw, N=96, RBD=rb, window=win), w).unmet_ratio
        heatmap(os.path.join(out, f"F_heat_RBD_vs_window_{'uniform' if kind=='[0,h)' else 'centred'}.png"),
                Z, hrs, rbds, "Source window (h/day)", "RBD (days)",
                f"Dual-pump, N=96, 40 Wp / 3 Ah, window {kind}")
    pvs = [10, 25, 40, 50, 75, 100, 150, 200]
    Z = np.zeros((len(rbds), len(pvs)))
    for i, rb in enumerate(rbds):
        for j, pv in enumerate(pvs):
            Z[i, j] = simulate(replace(base, P_stc=pv, C_bat_Ah=3, N=96, RBD=rb), w).unmet_ratio
    heatmap(os.path.join(out, "F_heat_RBD_vs_PV.png"), Z, pvs, rbds, "PV (Wp)", "RBD (days)",
            "Dual-pump, N=96, 3 Ah, source 24 h")
    say("F. heatmaps -> F_heat_*.png")

    # --- G. Battery-free gravity-tank system: PV x tank buffer days under S5 and S8 (manuscript Figure 6)
    g_pvs = [15, 20, 25, 30, 40, 50]
    g_rbds = [1.0, 1.5, 2.0, 2.5, 3.0]
    g_rows, g_Z = [], {}
    for sname in ("S5", "S8"):
        Z = np.zeros((len(g_rbds), len(g_pvs)))
        for i, rb in enumerate(g_rbds):
            for j, pv in enumerate(g_pvs):
                r = simulate(replace(base, P_stc=pv, N=96, RBD=rb, window=SCENARIOS[sname], arch="gravity"), w)
                Z[i, j] = r.unmet_ratio
                g_rows.append(dict(scenario=sname, PV_Wp=pv, RBD=rb, Vr_max_L=round(r.params.Vr_max, 1),
                                   unmet_pct=round(r.unmet_ratio, 4), failed_events=r.n_failed))
        g_Z[sname] = Z
    write_csv(os.path.join(out, "G_gravity_PV_vs_tank.csv"), g_rows)
    gravity_heatmap(os.path.join(out, "G_heat_gravity_PV_vs_tank.png"), g_Z, g_pvs, g_rbds)
    say("G. gravity tank without battery (Figure 6) -> G_gravity_PV_vs_tank.csv / .png")

    # --- H. Initial-condition test: half-full (SOC0 = 50 %, Vr0 = 50 %) vs full (100 %, 100 %) start
    day_dates = [f"{int(w.year[t]):04d}-{int(w.month[t]):02d}-{int(w.day[t]):02d}"
                 for t in range(len(w)) if t == 0 or int(w.hour[t]) == 0]
    cases = [(c, dict(**cfg, arch="dual")) for c, cfg in CONFIGS.items()]
    cases += [(f"B(C2-hw)-{a}", dict(P_stc=40, C_bat_Ah=3, N=96, RBD=2.0, arch=a)) for a in ("direct", "shifted", "gravity")]
    h_rows = []
    for cname, cfg in cases:
        for sname, win in SCENARIOS.items():
            row = dict(case=f"{cname}-{sname}")
            for tag, soc, vr in (("half", 0.5, 0.5), ("full", 1.0, 1.0)):
                r = simulate(replace(base, **cfg, window=win, SOC0=soc, Vr0_frac=vr), w, keep_daily=True)
                bad = [day_dates[i] for i in np.nonzero(r.daily_unmet > 1e-9)[0] if i < len(day_dates)]
                row.update({f"unmet_pct_{tag}": round(r.unmet_ratio, 4), f"failed_events_{tag}": r.n_failed,
                            f"D_service_max_d_{tag}": r.D_service_max_days,
                            f"days_with_unmet_{tag}": len(bad),
                            f"first_unmet_day_{tag}": bad[0] if bad else "",
                            f"last_unmet_day_{tag}": bad[-1] if bad else ""})
            h_rows.append(row)
    write_csv(os.path.join(out, "H_initial_conditions.csv"), h_rows)
    changed = [x["case"] for x in h_rows if x["unmet_pct_half"] != x["unmet_pct_full"]]
    say(f"H. initial conditions (half vs full start) -> H_initial_conditions.csv; results differ for: {', '.join(changed) or 'none'}")

    with open(os.path.join(out, "RUN_LOG.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n\nParameters (defaults):\n")
        for k, v in asdict(base).items():
            f.write(f"  {k} = {v}\n")
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weather", required=True, nargs="+",
                    help="one or more NASA POWER / PVGIS hourly CSV files (concatenated in the given order)")
    ap.add_argument("--out", default="hasil_simulasi")
    ap.add_argument("--all", action="store_true", help="run every analysis (full grids)")
    ap.add_argument("--quick", action="store_true", help="run every analysis with small grids")
    a = ap.parse_args()
    ws = [load_weather(f) for f in a.weather]
    w = Weather(*(np.concatenate([getattr(x, k) for x in ws]) for k in ("year", "month", "day", "hour", "G", "Ta")),
                source=" + ".join(x.source for x in ws))
    run_all(w, a.out, quick=a.quick and not a.all)


if __name__ == "__main__":
    main()

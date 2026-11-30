"""
Formula 1 MDP Parameter Estimation, Statistical Diagnostics & Sanity Checks.

Reads outputs produced by `src/ingest_and_clean.py` (or triggers ingestion if missing)
and estimates empirical parameters for the Pit Stop Strategy MDP:
  1. Safety Car / VSC Markov Chain transition matrix P(SC_{t+1} | SC_t) + Markov tests
  2. Pit Stop Time Loss under Green Flag vs. SC/VSC
  3. Fuel-Corrected Tire Degradation f(C, a_t) + eps (eps ~ N(0, sigma^2))
  4. Automated Data Anomaly & Sanity-Check Report

Usage:
    python src/estimate_mdp_params.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

# Allow running directly as `python src/estimate_mdp_params.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ingest_and_clean import (  # noqa: E402
    DATA_DIR,
    DRY_COMPOUNDS,
    compute_transition_matrix,
    run_ingestion,
)

FUEL_EFFECT_SEC_PER_LAP = 0.055  # Approximate pace gain per lap as fuel burns off


def load_or_ingest_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load preprocessed CSV datasets, running ingestion first if they do not exist."""
    raw_path = data_dir / "track_status_driver_laps.csv"
    race_path = data_dir / "track_status_race_level.csv"
    clean_path = data_dir / "clean_green_laps.csv"

    if not (raw_path.exists() and race_path.exists() and clean_path.exists()):
        print("[Info] Processed datasets not found. Running ingestion pipeline...")
        out = run_ingestion(data_dir=data_dir)
        return out["raw_laps"], out["race_status"], out["clean_green"]

    raw_laps = pd.read_csv(raw_path, dtype={"TrackStatus": str, "TrackStatusStr": str})
    race_status = pd.read_csv(race_path, dtype={"LeaderTrackStatus": str, "UniqueTrackStatuses": str})
    clean_green = pd.read_csv(clean_path, dtype={"TrackStatus": str, "TrackStatusStr": str})
    return raw_laps, race_status, clean_green


# ---------------------------------------------------------------------------
# 1. Safety Car / VSC Markov Chain & Statistical Tests
# ---------------------------------------------------------------------------
def markov_order_0_vs_1_test(counts_2x2: np.ndarray) -> dict[str, float]:
    """
    Anderson-Goodman Likelihood Ratio (G^2) and Fisher Exact Test for:
      H0: 0th-order (i.i.d. Bernoulli) vs. H1: 1st-order Markov chain.
    For r=2 states, df = (r - 1)^2 = 1.
    """
    n_tot = counts_2x2.sum()
    row_sums = counts_2x2.sum(axis=1)
    col_sums = counts_2x2.sum(axis=0)

    g2 = 0.0
    for i in range(2):
        for j in range(2):
            obs = counts_2x2[i, j]
            if obs > 0 and row_sums[i] > 0 and col_sums[j] > 0:
                exp = row_sums[i] * col_sums[j] / n_tot
                g2 += 2.0 * obs * np.log(obs / exp)

    p_g2 = float(1.0 - stats.chi2.cdf(g2, df=1))
    _, p_fisher = stats.fisher_exact(counts_2x2)
    return {"G2": float(g2), "df": 1, "p_value_G2": p_g2, "p_value_fisher": float(p_fisher)}


def markov_order_1_vs_2_test(race_status: pd.DataFrame, state_col: str = "SC_VSC_Leader") -> dict[str, float]:
    """
    Anderson-Goodman Likelihood Ratio Test for:
      H0: 1st-order Markov vs. H1: 2nd-order Markov.
    For r=2 states, df = r * (r - 1)^2 = 2.
    """
    n_ijk = np.zeros((2, 2, 2), dtype=int)
    for _, grp in race_status.groupby(["Year", "Event"], sort=True):
        grp = grp.sort_values("LapNumber")
        s = grp[state_col].to_numpy(dtype=int)
        laps = grp["LapNumber"].to_numpy(dtype=int)
        for t in range(len(s) - 2):
            if laps[t + 1] == laps[t] + 1 and laps[t + 2] == laps[t + 1] + 1:
                n_ijk[s[t], s[t + 1], s[t + 2]] += 1

    n_ij = n_ijk.sum(axis=2)
    n_jk = n_ijk.sum(axis=0)
    n_j = n_ijk.sum(axis=(0, 2))

    g2 = 0.0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                obs = n_ijk[i, j, k]
                if obs > 0 and n_j[j] > 0 and n_ij[i, j] > 0 and n_jk[j, k] > 0:
                    exp = (n_ij[i, j] * n_jk[j, k]) / n_j[j]
                    g2 += 2.0 * obs * np.log(obs / exp)

    df = 2 * (2 - 1) ** 2
    p_val = float(1.0 - stats.chi2.cdf(g2, df=df))
    return {"G2": float(g2), "df": df, "p_value_G2": p_val, "n_triplets": int(n_ijk.sum())}


def markov_homogeneity_across_races(race_status: pd.DataFrame, state_col: str = "SC_VSC_Leader") -> dict[str, float]:
    """
    Anderson-Goodman Likelihood Ratio Test for homogeneity across K races:
      H0: Same transition matrix across races vs. H1: Race-specific transition matrices.
    For r=2 states and K races, df = (K - 1) * r * (r - 1).
    """
    race_groups = list(race_status.groupby(["Year", "Event"], sort=True))
    k_races = len(race_groups)
    block_counts = np.zeros((k_races, 2, 2), dtype=int)

    for b, (_, grp) in enumerate(race_groups):
        c_df, _ = compute_transition_matrix(grp, state_col)
        block_counts[b] = c_df.to_numpy(dtype=int)

    pooled = block_counts.sum(axis=0)
    row_pooled = pooled.sum(axis=1)
    row_blocks = block_counts.sum(axis=2)

    g2 = 0.0
    for b in range(k_races):
        for i in range(2):
            for j in range(2):
                obs = block_counts[b, i, j]
                if obs > 0 and row_pooled[i] > 0 and row_blocks[b, i] > 0 and pooled[i, j] > 0:
                    exp = (row_blocks[b, i] * pooled[i, j]) / row_pooled[i]
                    g2 += 2.0 * obs * np.log(obs / exp)

    df = (k_races - 1) * 2 * (2 - 1)
    p_val = float(1.0 - stats.chi2.cdf(g2, df=df)) if df > 0 else np.nan
    return {"G2": float(g2), "df": df, "p_value_G2": p_val, "n_races": k_races}


def analyze_track_status_markov(race_status: pd.DataFrame) -> None:
    """Print Safety Car / VSC Markov chain estimates and hypothesis tests."""
    print("=" * 84)
    print("1. SAFETY CAR / VSC MARKOV CHAIN ESTIMATION (RACE-LEVEL LAP TIMELINE)")
    print("=" * 84)

    for state_col, label in [
        ("SC_VSC_Leader", "Primary: Race Leader TrackStatus"),
        ("SC_VSC_AnyDriver", "Sensitivity: Any-Driver TrackStatus"),
    ]:
        counts_df, probs_df = compute_transition_matrix(race_status, state_col)
        c = counts_df.to_numpy(dtype=int)
        p = probs_df.to_numpy(dtype=float)

        print(f"\n--- {label} ({state_col}) ---")
        print("Transition Counts N_{ij} (pooled 2023-2024):")
        print(counts_df.to_string())
        print("\nEmpirical MLE Transition Matrix P(SC_{t+1} | SC_t):")
        print(probs_df.round(4).to_string())

        p01 = p[0, 1]
        p10 = p[1, 0]
        if not np.isnan(p01) and not np.isnan(p10) and (p01 + p10) > 0:
            pi_sc = p01 / (p01 + p10)
            exp_sc_dur = 1.0 / p10 if p10 > 0 else np.inf
            exp_green_dur = 1.0 / p01 if p01 > 0 else np.inf
            print(
                f"\nStationary P(SC/VSC): {pi_sc:.4f} | "
                f"Expected SC/VSC sojourn: {exp_sc_dur:.2f} laps | "
                f"Expected Green run: {exp_green_dur:.2f} laps"
            )

        # Per-race breakdown
        print("\nPer-Race SC/VSC Summary:")
        for (year, event), grp in race_status.groupby(["Year", "Event"], sort=True):
            sc_laps = grp.loc[grp[state_col] == 1, "LapNumber"].tolist()
            c_r, p_r = compute_transition_matrix(grp, state_col)
            print(
                f"  {year} {event}: {len(grp)} laps | SC/VSC laps={sc_laps} | "
                f"P(1|0)={p_r.iloc[0, 1]:.4f}, P(1|1)={p_r.iloc[1, 1] if pd.notna(p_r.iloc[1, 1]) else np.nan:.4f}"
            )

        # Statistical tests (only print full test table for primary)
        if state_col == "SC_VSC_Leader":
            t01 = markov_order_0_vs_1_test(c)
            t12 = markov_order_1_vs_2_test(race_status, state_col)
            thom = markov_homogeneity_across_races(race_status, state_col)
            print("\nStatistical Markov Diagnostics (Pilot Sample Warning: N=2 races, sparse SC counts):")
            print(
                f"  Order 0 vs 1 (i.i.d. vs Markov):  G2={t01['G2']:.3f}, df={t01['df']}, "
                f"p(chi2)={t01['p_value_G2']:.4g}, p(Fisher exact)={t01['p_value_fisher']:.4g}"
            )
            print(
                f"  Order 1 vs 2 (Markov memory):     G2={t12['G2']:.3f}, df={t12['df']}, "
                f"p(chi2)={t12['p_value_G2']:.4g} (n_triplets={t12['n_triplets']})"
            )
            print(
                f"  Race Homogeneity (2023 vs 2024):  G2={thom['G2']:.3f}, df={thom['df']}, "
                f"p(chi2)={thom['p_value_G2']:.4g}"
            )


# ---------------------------------------------------------------------------
# 2. Pit Stop Loss Estimation (Green vs. SC/VSC)
# ---------------------------------------------------------------------------
def estimate_pit_stop_losses(
    raw_laps: pd.DataFrame, race_status: pd.DataFrame, clean_green: pd.DataFrame
) -> pd.DataFrame:
    """
    Estimate pit stop time loss under Green Flag vs. SC/VSC.

    For each driver pit stop (in-lap k with PitInTime, out-lap k+1 with PitOutTime):
      - Green-flag pit loss:
          (T_in + T_out) - (expected_clean_T_k + expected_clean_T_{k+1}),
        where expected clean pace is estimated from the driver's surrounding clean green laps
        in [k-4, k-1] U [k+2, k+5], fuel-adjusted to laps k and k+1.
      - SC/VSC incremental pit loss (the true MDP cost vs staying out under SC/VSC):
          (T_in + T_out) - (median_stayout_T_k + median_stayout_T_{k+1}),
        comparing against non-pitting drivers on the exact same SC/VSC laps k and k+1.
      - Also computes PitLaneDuration = PitOutTime(k+1) - PitInTime(k) as physical cross-check.
    """
    # Map race-level SC/VSC flag onto laps
    race_sc_map = race_status.set_index(["Year", "LapNumber"])["SC_VSC_AnyDriver"].to_dict()
    race_red_map = race_status.set_index(["Year", "LapNumber"])["HasRed_AnyDriver"].to_dict()

    # Precompute median lap times of non-pitting drivers per (Year, LapNumber) AND per (Year, LapNumber, SC_VSC_State)
    non_pit = raw_laps[
        raw_laps["PitInTime_sec"].isna()
        & raw_laps["PitOutTime_sec"].isna()
        & raw_laps["LapTime_sec"].notna()
    ]
    field_stayout_median = non_pit.groupby(["Year", "LapNumber"])["LapTime_sec"].median().to_dict()
    field_stayout_count = non_pit.groupby(["Year", "LapNumber"])["LapTime_sec"].count().to_dict()
    matched_stayout_median = (
        non_pit.groupby(["Year", "LapNumber", "SC_VSC_State"])["LapTime_sec"].median().to_dict()
    )
    matched_stayout_count = (
        non_pit.groupby(["Year", "LapNumber", "SC_VSC_State"])["LapTime_sec"].count().to_dict()
    )

    # Index clean green laps by (Year, Driver) for surrounding pace lookup
    clean_by_yd = {
        key: grp.sort_values("LapNumber")
        for key, grp in clean_green.groupby(["Year", "Driver"])
    }

    records: list[dict] = []
    for (year, driver), grp in raw_laps.groupby(["Year", "Driver"], sort=True):
        grp = grp.sort_values("LapNumber").reset_index(drop=True)
        in_laps = grp[grp["PitInTime_sec"].notna()]

        for _, in_row in in_laps.iterrows():
            k = int(in_row["LapNumber"])
            out_matches = grp[grp["LapNumber"] == k + 1]
            if out_matches.empty:
                continue  # Retired in pits or ended race in pits
            out_row = out_matches.iloc[0]

            if pd.isna(in_row["LapTime_sec"]) or pd.isna(out_row["LapTime_sec"]):
                continue

            # Exclude red-flag pit stops
            if (
                int(in_row["HasRed"]) == 1
                or int(out_row["HasRed"]) == 1
                or race_red_map.get((year, k), 0) == 1
                or race_red_map.get((year, k + 1), 0) == 1
            ):
                continue

            # Regime classification
            is_sc_vsc = (
                int(in_row["SC_VSC_State"]) == 1
                or int(out_row["SC_VSC_State"]) == 1
                or race_sc_map.get((year, k), 0) == 1
                or race_sc_map.get((year, k + 1), 0) == 1
            )
            is_pure_green = (
                (not is_sc_vsc)
                and (str(in_row["TrackStatusStr"]) == "1")
                and (str(out_row["TrackStatusStr"]) == "1")
            )
            regime = "SC/VSC" if is_sc_vsc else ("Green" if is_pure_green else "Yellow/Mixed")

            # Check weather/wet transition
            is_wet_stop = (
                bool(in_row["Rainfall"])
                or bool(out_row["Rainfall"])
                or (in_row["Compound"] not in DRY_COMPOUNDS)
                or (out_row["Compound"] not in DRY_COMPOUNDS)
            )

            in_out_total = float(in_row["LapTime_sec"] + out_row["LapTime_sec"])
            pit_lane_dur = (
                float(out_row["PitOutTime_sec"] - in_row["PitInTime_sec"])
                if pd.notna(out_row["PitOutTime_sec"]) and pd.notna(in_row["PitInTime_sec"])
                else np.nan
            )

            # 1) Driver surrounding clean green-flag pace (fuel-corrected to laps k and k+1)
            surrounding_loss = np.nan
            n_surr = 0
            drv_clean = clean_by_yd.get((year, driver))
            if drv_clean is not None and not drv_clean.empty:
                window = drv_clean[
                    ((drv_clean["LapNumber"] >= k - 4) & (drv_clean["LapNumber"] <= k - 1))
                    | ((drv_clean["LapNumber"] >= k + 2) & (drv_clean["LapNumber"] <= k + 5))
                ]
                # Restrict to dry non-rain surrounding laps if possible
                dry_window = window[~window["Rainfall"].astype(bool)]
                if len(dry_window) >= 2:
                    window = dry_window
                n_surr = len(window)
                if n_surr >= 2:
                    # Fuel-adjust each surrounding lap to lap k: T_adj_to_k = T_j - 0.055 * (k - j)
                    adj_to_k = window["LapTime_sec"] - FUEL_EFFECT_SEC_PER_LAP * (k - window["LapNumber"])
                    expected_k = float(adj_to_k.median())
                    expected_k1 = expected_k - FUEL_EFFECT_SEC_PER_LAP
                    surrounding_loss = in_out_total - (expected_k + expected_k1)

            # 2) Relative to non-pitting field on the exact same laps (k, k+1) matched by SC_VSC_State
            in_sc = int(in_row["SC_VSC_State"])
            out_sc = int(out_row["SC_VSC_State"])
            med_k = matched_stayout_median.get((year, k, in_sc), field_stayout_median.get((year, k), np.nan))
            med_k1 = matched_stayout_median.get((year, k + 1, out_sc), field_stayout_median.get((year, k + 1), np.nan))
            cnt_k = matched_stayout_count.get((year, k, in_sc), field_stayout_count.get((year, k), 0))
            cnt_k1 = matched_stayout_count.get((year, k + 1, out_sc), field_stayout_count.get((year, k + 1), 0))
            relative_field_loss = (
                in_out_total - (med_k + med_k1)
                if (pd.notna(med_k) and pd.notna(med_k1) and cnt_k >= 3 and cnt_k1 >= 3)
                else np.nan
            )

            records.append(
                {
                    "Year": int(year),
                    "Driver": driver,
                    "InLap": k,
                    "Position": in_row["Position"],
                    "Regime": regime,
                    "InLapSC": in_sc,
                    "OutLapSC": out_sc,
                    "IsWetOrInterStop": is_wet_stop,
                    "CompoundFrom": in_row["Compound"],
                    "CompoundTo": out_row["Compound"],
                    "InLap_sec": float(in_row["LapTime_sec"]),
                    "OutLap_sec": float(out_row["LapTime_sec"]),
                    "InOutTotal_sec": in_out_total,
                    "PitLaneDur_sec": pit_lane_dur,
                    "PitLoss_vs_GreenPace_sec": surrounding_loss,
                    "PitLoss_vs_SameLapField_sec": relative_field_loss,
                    "NumSurroundingCleanLaps": n_surr,
                }
            )

    pit_df = pd.DataFrame(records)

    print("\n" + "=" * 84)
    print("2. PIT STOP TIME LOSS ESTIMATION (GREEN FLAG VS. SC/VSC)")
    print("=" * 84)

    # Filter extreme mechanical/penalty stops (e.g. pit lane duration > 45s indicates front wing change or time penalty)
    normal_stops = pit_df[pit_df["PitLaneDur_sec"].isna() | (pit_df["PitLaneDur_sec"] <= 45.0)].copy()
    long_stops = pit_df[pit_df["PitLaneDur_sec"] > 45.0]

    # Separate pure SC/VSC stops (both in-lap & out-lap under SC/VSC, excluding leader SC queue pick-up lap)
    pure_sc_stops = normal_stops[
        (normal_stops["Regime"] == "SC/VSC")
        & (normal_stops["InLapSC"] == 1)
        & (normal_stops["OutLapSC"] == 1)
    ]
    pure_sc_no_pickup = pure_sc_stops[pure_sc_stops["OutLap_sec"] < 160.0]

    summary_rows = []
    for label, sub in [
        ("Green Flag (Dry stops, PitLane<=45s)", normal_stops[(normal_stops["Regime"] == "Green") & (~normal_stops["IsWetOrInterStop"])]),
        ("Green Flag (All stops, PitLane<=45s)", normal_stops[normal_stops["Regime"] == "Green"]),
        ("SC / VSC   (All SC-touched stops)", normal_stops[normal_stops["Regime"] == "SC/VSC"]),
        ("SC / VSC   (Pure SC/VSC, excl. SC pick-up)", pure_sc_no_pickup),
        ("Yellow/Mix (All stops, PitLane<=45s)", normal_stops[normal_stops["Regime"] == "Yellow/Mixed"]),
    ]:
        if sub.empty:
            continue
        summary_rows.append(
            {
                "Regime / Subset": label,
                "N_Stops": len(sub),
                "PitLaneDur_Med (s)": sub["PitLaneDur_sec"].median(),
                "Loss_vs_GreenPace_Mean (s)": sub["PitLoss_vs_GreenPace_sec"].mean(),
                "Loss_vs_GreenPace_Med (s)": sub["PitLoss_vs_GreenPace_sec"].median(),
                "Loss_vs_SameLapField_Mean (s)": sub["PitLoss_vs_SameLapField_sec"].mean(),
                "Loss_vs_SameLapField_Med (s)": sub["PitLoss_vs_SameLapField_sec"].median(),
                "Loss_vs_SameLapField_SD (s)": sub["PitLoss_vs_SameLapField_sec"].std(),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    print("\nSummary Table (Recommended MDP Pit Cost: Green -> vs GreenPace; SC/VSC -> vs SameLapField):")
    print(summary_df.round(2).to_string(index=False))

    if not long_stops.empty:
        print(f"\n[Sanity Check] Excluded {len(long_stops)} anomalous slow stops (PitLaneDur > 45s, e.g. wing change/penalty):")
        print(long_stops[["Year", "Driver", "InLap", "Regime", "PitLaneDur_sec", "CompoundFrom", "CompoundTo"]].round(2).to_string(index=False))

    print("\n[Note on SC/VSC Pit Loss]")
    print("  Comparing (in-lap + out-lap) under SC/VSC directly against *green-flag* pace inflates")
    print("  the number because the SC slowdown itself adds ~35-50s across two laps. The true MDP")
    print("  incremental cost ('cheap pit stop') is 'Loss_vs_SameLapField': pitting vs staying out")
    print("  on the exact same SC/VSC laps.")

    return pit_df


# ---------------------------------------------------------------------------
# 3. Fuel-Corrected Tire Degradation Regression
# ---------------------------------------------------------------------------
def fit_pooled_ols(df: pd.DataFrame) -> pd.DataFrame:
    """Simple pooled OLS: FuelCorrectedLapTime = a + b * TyreLife + eps, per compound."""
    rows = []
    for comp in DRY_COMPOUNDS:
        sub = df[df["Compound"] == comp]
        if len(sub) < 3:
            continue
        x = sub["TyreLife"].to_numpy(dtype=float)
        y = sub["FuelCorrectedLapTime_sec"].to_numpy(dtype=float)
        res = stats.linregress(x, y)
        y_hat = res.intercept + res.slope * x
        resid = y - y_hat
        sigma = float(np.sqrt(np.sum(resid**2) / (len(sub) - 2)))
        rows.append(
            {
                "Compound": comp,
                "N_Laps": len(sub),
                "TyreLife_Range": f"{int(x.min())}-{int(x.max())}",
                "Intercept_EmptyTank (s)": res.intercept,
                "Deg_Slope (s/lap)": res.slope,
                "Slope_SE": res.stderr,
                "Residual_Sigma (s)": sigma,
                "R2": res.rvalue**2,
            }
        )
    return pd.DataFrame(rows)


def fit_within_stint_fe_ols(df: pd.DataFrame, min_stint_laps: int = 4) -> pd.DataFrame:
    """
    Driver-Stint Fixed-Effects OLS (within-stint demeaning) per compound.
    Removes car performance, driver pace, and year-to-year baseline differences so that
    the slope isolates pure tire degradation f(C, a_t) and sigma isolates lap-to-lap noise.
    """
    rows = []
    for comp in DRY_COMPOUNDS:
        sub = df[df["Compound"] == comp].copy()
        stint_sizes = sub.groupby(["Year", "Driver", "Stint"])["LapTime_sec"].transform("count")
        sub = sub[stint_sizes >= min_stint_laps].copy()
        if len(sub) < 5:
            continue

        # Demean within (Year, Driver, Stint)
        grp_keys = ["Year", "Driver", "Stint"]
        sub["x_dm"] = sub["TyreLife"] - sub.groupby(grp_keys)["TyreLife"].transform("mean")
        sub["y_dm"] = sub["FuelCorrectedLapTime_sec"] - sub.groupby(grp_keys)["FuelCorrectedLapTime_sec"].transform("mean")

        x = sub["x_dm"].to_numpy(dtype=float)
        y = sub["y_dm"].to_numpy(dtype=float)
        sxx = float(np.sum(x**2))
        if sxx <= 0:
            continue

        slope = float(np.sum(x * y) / sxx)
        resid = y - slope * x
        n_obs = len(sub)
        n_stints = int(sub.groupby(grp_keys).ngroups)
        dof = max(n_obs - n_stints - 1, 1)
        sigma = float(np.sqrt(np.sum(resid**2) / dof))
        slope_se = float(sigma / np.sqrt(sxx))
        sst = float(np.sum(y**2))
        r2_within = float(1.0 - np.sum(resid**2) / sst) if sst > 0 else np.nan
        mean_base_lap = float((sub["FuelCorrectedLapTime_sec"] - slope * sub["TyreLife"]).mean())

        rows.append(
            {
                "Compound": comp,
                "N_Laps": n_obs,
                "N_Stints": n_stints,
                "TyreLife_Range": f"{int(sub['TyreLife'].min())}-{int(sub['TyreLife'].max())}",
                "Mean_Base_EmptyTank (s)": mean_base_lap,
                "Deg_Slope (s/lap)": slope,
                "Slope_SE": slope_se,
                "Within_Sigma (s)": sigma,
                "R2_Within": r2_within,
            }
        )
    return pd.DataFrame(rows)


def analyze_tire_degradation(clean_green: pd.DataFrame) -> pd.DataFrame:
    """Compute fuel-corrected tire degradation under raw-clean vs dry-filtered views."""
    df = clean_green.copy()
    # Fuel correction normalized to empty tank at final lap (TotalRaceLaps):
    # Earlier laps carry (TotalRaceLaps - LapNumber) laps of extra fuel -> subtract fuel weight penalty.
    df["FuelCorrectedLapTime_sec"] = (
        df["LapTime_sec"] - FUEL_EFFECT_SEC_PER_LAP * (df["TotalRaceLaps"] - df["LapNumber"])
    )

    # Identify rain-affected & extreme within-stint outlier laps (e.g., slicks on damp track in 2024)
    stint_median = df.groupby(["Year", "Driver", "Stint"])["FuelCorrectedLapTime_sec"].transform("median")
    df["StintDev_sec"] = df["FuelCorrectedLapTime_sec"] - stint_median
    df["IsRainOrDampOutlier"] = (df["Rainfall"].astype(bool)) | (df["StintDev_sec"].abs() > 3.0)

    print("\n" + "=" * 84)
    print(f"3. FUEL-CORRECTED TIRE DEGRADATION (Fuel Burn = -{FUEL_EFFECT_SEC_PER_LAP:.3f} s/lap)")
    print("=" * 84)

    print("\n[A] Simple Pooled OLS — All Clean Green-Flag Laps (2023 + 2024):")
    print("    (Caution: mixes car speed differences across teams + 2024 damp-track slick laps)")
    pooled_all = fit_pooled_ols(df)
    print(pooled_all.round(4).to_string(index=False))

    print("\n[B] Driver-Stint Fixed-Effects OLS — All Clean Green-Flag Laps (2023 + 2024):")
    fe_all = fit_within_stint_fe_ols(df)
    print(fe_all.round(4).to_string(index=False))

    dry_df = df[~df["IsRainOrDampOutlier"]].copy()
    print(
        f"\n[C] Driver-Stint Fixed-Effects OLS — Dry-Only Clean Laps "
        f"(excluded {int(df['IsRainOrDampOutlier'].sum())} rain/damp-outlier laps):"
    )
    fe_dry = fit_within_stint_fe_ols(dry_df)
    print(fe_dry.round(4).to_string(index=False))

    print("\n[D] Per-Year Breakdown (Dry-Only Fixed-Effects OLS — Sanity Check 2023 vs 2024):")
    for year in sorted(dry_df["Year"].unique()):
        print(f"  -- Year {year} --")
        fe_y = fit_within_stint_fe_ols(dry_df[dry_df["Year"] == year])
        print(fe_y.round(4).to_string(index=False))

    return df


# ---------------------------------------------------------------------------
# 4. Automated Data Anomaly & Sanity-Check Report
# ---------------------------------------------------------------------------
def report_data_anomalies(
    raw_laps: pd.DataFrame, race_status: pd.DataFrame, clean_scored: pd.DataFrame
) -> None:
    """Detect and print key empirical anomalies found in the Silverstone pilot dataset."""
    print("\n" + "=" * 84)
    print("4. DATA ANOMALIES & SANITY-CHECK REPORT (2023-2024 SILVERSTONE)")
    print("=" * 84)

    # 1. Observed multi-status TrackStatus strings
    status_counts = raw_laps["TrackStatusStr"].value_counts()
    print("\n[Anomaly Check 1] Observed TrackStatus strings across raw driver-laps:")
    for st, cnt in status_counts.items():
        print(f"  TrackStatus='{st}': {cnt} driver-laps")

    # 2. Discrepancies between Leader SC/VSC and Any-Driver SC/VSC
    diff_sc = race_status[race_status["SC_VSC_Leader"] != race_status["SC_VSC_AnyDriver"]]
    print(
        f"\n[Anomaly Check 2] Leader vs Any-Driver SC/VSC lap disagreements: {len(diff_sc)} lap(s)"
    )
    if not diff_sc.empty:
        print(
            diff_sc[
                ["Year", "LapNumber", "LeaderTrackStatus", "UniqueTrackStatuses"]
            ].to_string(index=False)
        )

    # 3. Rain / damp-track slick laps surviving green-flag dry-compound filter
    rain_slick = clean_scored[clean_scored["Rainfall"].astype(bool)]
    outlier_slick = clean_scored[clean_scored["StintDev_sec"].abs() > 3.0]
    print(
        f"\n[Anomaly Check 3] Clean green-flag slick laps with Rainfall==True: {len(rain_slick)} "
        f"| with |StintDev| > 3.0s: {len(outlier_slick)}"
    )
    if not outlier_slick.empty:
        by_yr_lap = (
            outlier_slick.groupby(["Year", "LapNumber"])
            .agg(
                n_drivers=("Driver", "count"),
                mean_lap_sec=("LapTime_sec", "mean"),
                max_dev_sec=("StintDev_sec", "max"),
                rain_any=("Rainfall", "any"),
            )
            .reset_index()
        )
        print("  Affected (Year, LapNumber) clusters (slick tires on wet/damp track):")
        print(by_yr_lap.round(2).to_string(index=False))

    # 4. Compound distribution per year in clean green dataset
    print("\n[Anomaly Check 4] Clean green-flag dry-compound lap counts by Year:")
    ct = pd.crosstab(clean_scored["Year"], clean_scored["Compound"])
    print(ct.to_string())

    # 5. Missing values in core fields of raw_laps
    print("\n[Anomaly Check 5] Missing values in core columns (raw_laps):")
    for col in ["LapTime_sec", "Compound", "TyreLife", "TrackStatusStr", "IsAccurate", "Deleted"]:
        if col in raw_laps.columns:
            n_miss = int(raw_laps[col].isna().sum())
            print(f"  {col:16s}: {n_miss} missing / {len(raw_laps)}")


def main() -> None:
    raw_laps, race_status, clean_green = load_or_ingest_data()
    analyze_track_status_markov(race_status)
    estimate_pit_stop_losses(raw_laps, race_status, clean_green)
    clean_scored = analyze_tire_degradation(clean_green)
    report_data_anomalies(raw_laps, race_status, clean_scored)


if __name__ == "__main__":
    main()

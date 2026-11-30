"""
Formula 1 MDP Parameter Estimation, Statistical Diagnostics & Sanity Checks (2018-2025).

Reads the local datasets produced by `src/ingest_and_clean.py` (already versioned in `data/`):
  - data/driver_laps_2018_2025.parquet   : one row per driver-lap
  - data/race_level_laps_2018_2025.csv   : one row per race-lap (leader-anchored track regime)
  - data/races_metadata.csv              : one row per race

and estimates empirical parameters for the Pit Stop Strategy MDP:
  1. Safety Car / VSC Markov Chain transition matrix P(SC_{t+1} | SC_t) + Markov tests
  2. Pit Stop Time Loss under Green Flag vs. SC/VSC
  3. Fuel-Corrected Tire Degradation f(C, a_t) + eps (eps ~ N(0, sigma^2))
  4. Automated Data Anomaly & Sanity-Check Report

This script does NOT need `fastf1` or network access.

Usage:
    python src/estimate_mdp_params.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
FUEL_EFFECT_SEC_PER_LAP = 0.055  # Approximate pace gain per lap as fuel burns off


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load driver-laps, race-level timeline, race metadata and derive the clean green-lap set."""
    raw_laps = pd.read_parquet(data_dir / "driver_laps_2018_2025.parquet")
    raw_laps = raw_laps.dropna(subset=["LapNumber"]).copy()
    raw_laps["LapNumber"] = raw_laps["LapNumber"].astype(int)
    raw_laps["Rainfall"] = raw_laps["is_wet_lap"].astype(bool)
    raw_laps["TotalRaceLaps"] = raw_laps["TotalLaps"]

    race_status = pd.read_csv(
        data_dir / "race_level_laps_2018_2025.csv",
        dtype={"LeaderTrackStatus": str, "UniqueTrackStatuses": str},
    )
    race_status["LapNumber"] = race_status["LapNumber"].astype(int)
    races_meta = pd.read_csv(data_dir / "races_metadata.csv")

    clean_green = raw_laps[
        (raw_laps["LapNumber"] > 1)
        & raw_laps["PitInTime_sec"].isna()
        & raw_laps["PitOutTime_sec"].isna()
        & (raw_laps["TrackStatusStr"] == "1")
        & raw_laps["IsAccurate"].astype(bool)
        & (~raw_laps["Deleted"].astype(bool))
        & raw_laps["Compound"].isin(DRY_COMPOUNDS)
        & (~raw_laps["Rainfall"])
        & raw_laps["LapTime_sec"].notna()
        & raw_laps["TyreLife"].notna()
        & raw_laps["Stint"].notna()
    ].copy()
    return raw_laps, race_status, clean_green, races_meta


def compute_transition_matrix(
    race_status: pd.DataFrame, state_col: str = "SC_VSC_Leader"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Count lap-to-lap transitions of a binary state, per race (never across race boundaries),
    and return (counts N_ij, MLE probabilities P_ij). Rows with no observations are NaN.
    """
    counts = np.zeros((2, 2), dtype=int)
    for _, grp in race_status.groupby("RaceId", sort=False):
        grp = grp.sort_values("LapNumber")
        s = grp[state_col].to_numpy(dtype=int)
        laps = grp["LapNumber"].to_numpy(dtype=int)
        ok = laps[1:] == laps[:-1] + 1
        np.add.at(counts, (s[:-1][ok], s[1:][ok]), 1)

    labels = [0, 1]
    counts_df = pd.DataFrame(counts, index=labels, columns=labels)
    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.divide(
        counts, row_sums, out=np.full(counts.shape, np.nan, dtype=float), where=row_sums > 0
    )
    probs_df = pd.DataFrame(probs, index=labels, columns=labels)
    return counts_df, probs_df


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

    p_g2 = float(stats.chi2.sf(g2, df=1))
    _, p_fisher = stats.fisher_exact(counts_2x2)
    return {"G2": float(g2), "df": 1, "p_value_G2": p_g2, "p_value_fisher": float(p_fisher)}


def markov_order_1_vs_2_test(race_status: pd.DataFrame, state_col: str = "SC_VSC_Leader") -> dict[str, float]:
    """
    Anderson-Goodman Likelihood Ratio Test for:
      H0: 1st-order Markov vs. H1: 2nd-order Markov.
    For r=2 states, df = r * (r - 1)^2 = 2.
    """
    n_ijk = np.zeros((2, 2, 2), dtype=int)
    for _, grp in race_status.groupby("RaceId", sort=False):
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
    p_val = float(stats.chi2.sf(g2, df=df))
    return {"G2": float(g2), "df": df, "p_value_G2": p_val, "n_triplets": int(n_ijk.sum())}


def markov_homogeneity_across_races(race_status: pd.DataFrame, state_col: str = "SC_VSC_Leader") -> dict[str, float]:
    """
    Anderson-Goodman Likelihood Ratio Test for homogeneity across K races:
      H0: Same transition matrix across races vs. H1: Race-specific transition matrices.
    For r=2 states and K races, df = (K - 1) * r * (r - 1).
    """
    race_groups = list(race_status.groupby("RaceId", sort=True))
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
    p_val = float(stats.chi2.sf(g2, df=df)) if df > 0 else np.nan
    return {"G2": float(g2), "df": df, "p_value_G2": p_val, "n_races": k_races}


def analyze_track_status_markov(race_status: pd.DataFrame) -> None:
    """Print Safety Car / VSC Markov chain estimates and hypothesis tests."""
    n_races = race_status["RaceId"].nunique()
    years = f"{race_status['Year'].min()}-{race_status['Year'].max()}"
    print("=" * 84)
    print("1. SAFETY CAR / VSC MARKOV CHAIN ESTIMATION (RACE-LEVEL LAP TIMELINE)")
    print("=" * 84)
    print(f"Sample: {n_races} races, {len(race_status):,} race-laps ({years})")

    for state_col, label in [
        ("SC_VSC_Leader", "Primary: Race Leader TrackStatus"),
        ("SC_VSC_AnyDriver", "Sensitivity: Any-Driver TrackStatus"),
    ]:
        counts_df, probs_df = compute_transition_matrix(race_status, state_col)
        c = counts_df.to_numpy(dtype=int)
        p = probs_df.to_numpy(dtype=float)

        print(f"\n--- {label} ({state_col}) ---")
        print(f"Transition Counts N_ij (pooled {years}):")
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

        # Per-season breakdown
        print("\nPer-Season Summary:")
        rows = []
        for year, grp in race_status.groupby("Year", sort=True):
            c_y, p_y = compute_transition_matrix(grp, state_col)
            rows.append(
                {
                    "Year": int(year),
                    "Races": grp["RaceId"].nunique(),
                    "Laps": len(grp),
                    "SC/VSC_Lap_Share": float((grp[state_col] == 1).mean()),
                    "P(1|0)": p_y.iloc[0, 1],
                    "P(1|1)": p_y.iloc[1, 1],
                }
            )
        print(pd.DataFrame(rows).round(4).to_string(index=False))

        # Statistical tests (only print full test table for primary)
        if state_col == "SC_VSC_Leader":
            t01 = markov_order_0_vs_1_test(c)
            t12 = markov_order_1_vs_2_test(race_status, state_col)
            thom = markov_homogeneity_across_races(race_status, state_col)
            print(f"\nStatistical Markov Diagnostics (N={n_races} races):")
            print(
                f"  Order 0 vs 1 (i.i.d. vs Markov):  G2={t01['G2']:.3f}, df={t01['df']}, "
                f"p(chi2)={t01['p_value_G2']:.4g}, p(Fisher exact)={t01['p_value_fisher']:.4g}"
            )
            print(
                f"  Order 1 vs 2 (Markov memory):     G2={t12['G2']:.3f}, df={t12['df']}, "
                f"p(chi2)={t12['p_value_G2']:.4g} (n_triplets={t12['n_triplets']})"
            )
            print(
                f"  Race Homogeneity ({thom['n_races']} races):     G2={thom['G2']:.3f}, df={thom['df']}, "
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
    # Map race-level SC/VSC and red-flag indicators onto (race, lap)
    rs = race_status.set_index(["RaceId", "LapNumber"])
    race_sc_map = rs["SC_VSC_AnyDriver"].to_dict()
    race_red_map = rs["HasRed_AnyDriver"].to_dict()

    # Median lap times of non-pitting drivers per (race, lap) and per (race, lap, SC_VSC_State)
    non_pit = raw_laps[
        raw_laps["PitInTime_sec"].isna()
        & raw_laps["PitOutTime_sec"].isna()
        & raw_laps["LapTime_sec"].notna()
    ]
    field_stayout_median = non_pit.groupby(["RaceId", "LapNumber"])["LapTime_sec"].median().to_dict()
    field_stayout_count = non_pit.groupby(["RaceId", "LapNumber"])["LapTime_sec"].count().to_dict()
    matched_stayout_median = (
        non_pit.groupby(["RaceId", "LapNumber", "SC_VSC_State"])["LapTime_sec"].median().to_dict()
    )
    matched_stayout_count = (
        non_pit.groupby(["RaceId", "LapNumber", "SC_VSC_State"])["LapTime_sec"].count().to_dict()
    )

    # Index clean green laps by (RaceId, Driver) for surrounding pace lookup
    clean_by_rd = {
        key: grp.sort_values("LapNumber")
        for key, grp in clean_green.groupby(["RaceId", "Driver"])
    }

    records: list[dict] = []
    for (race_id, driver), grp in raw_laps.groupby(["RaceId", "Driver"], sort=True):
        grp = grp.sort_values("LapNumber").reset_index(drop=True)
        year = int(grp["Year"].iloc[0])
        by_lap = grp.set_index("LapNumber", drop=False)
        in_laps = grp[grp["PitInTime_sec"].notna()]

        for _, in_row in in_laps.iterrows():
            k = int(in_row["LapNumber"])
            if (k + 1) not in by_lap.index:
                continue  # Retired in pits or ended race in pits
            out_row = by_lap.loc[k + 1]
            if isinstance(out_row, pd.DataFrame):
                out_row = out_row.iloc[0]

            if pd.isna(in_row["LapTime_sec"]) or pd.isna(out_row["LapTime_sec"]):
                continue

            # Exclude red-flag pit stops
            if (
                int(in_row["HasRed"]) == 1
                or int(out_row["HasRed"]) == 1
                or race_red_map.get((race_id, k), 0) == 1
                or race_red_map.get((race_id, k + 1), 0) == 1
            ):
                continue

            # Regime classification
            is_sc_vsc = (
                int(in_row["SC_VSC_State"]) == 1
                or int(out_row["SC_VSC_State"]) == 1
                or race_sc_map.get((race_id, k), 0) == 1
                or race_sc_map.get((race_id, k + 1), 0) == 1
            )
            is_pure_green = (
                (not is_sc_vsc)
                and (str(in_row["TrackStatusStr"]) == "1")
                and (str(out_row["TrackStatusStr"]) == "1")
            )
            regime = "SC/VSC" if is_sc_vsc else ("Green" if is_pure_green else "Yellow/Mixed")

            # Weather / wet transition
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
            drv_clean = clean_by_rd.get((race_id, driver))
            if drv_clean is not None and not drv_clean.empty:
                window = drv_clean[
                    ((drv_clean["LapNumber"] >= k - 4) & (drv_clean["LapNumber"] <= k - 1))
                    | ((drv_clean["LapNumber"] >= k + 2) & (drv_clean["LapNumber"] <= k + 5))
                ]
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
            med_k = matched_stayout_median.get((race_id, k, in_sc), field_stayout_median.get((race_id, k), np.nan))
            med_k1 = matched_stayout_median.get((race_id, k + 1, out_sc), field_stayout_median.get((race_id, k + 1), np.nan))
            cnt_k = matched_stayout_count.get((race_id, k, in_sc), field_stayout_count.get((race_id, k), 0))
            cnt_k1 = matched_stayout_count.get((race_id, k + 1, out_sc), field_stayout_count.get((race_id, k + 1), 0))
            relative_field_loss = (
                in_out_total - (med_k + med_k1)
                if (pd.notna(med_k) and pd.notna(med_k1) and cnt_k >= 3 and cnt_k1 >= 3)
                else np.nan
            )

            records.append(
                {
                    "RaceId": race_id,
                    "Year": year,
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
    print(f"Pit stops analysed (non-red-flag, consecutive in/out laps): {len(pit_df):,}")

    # Filter extreme mechanical/penalty stops (pit lane duration > 45s: front wing change or time penalty)
    normal_stops = pit_df[pit_df["PitLaneDur_sec"].isna() | (pit_df["PitLaneDur_sec"] <= 45.0)].copy()
    long_stops = pit_df[pit_df["PitLaneDur_sec"] > 45.0]

    # Pure SC/VSC stops (both in-lap & out-lap under SC/VSC, excluding leader SC queue pick-up lap)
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
        print(f"\n[Sanity Check] Excluded {len(long_stops)} anomalous slow stops (PitLaneDur > 45s, e.g. wing change/penalty).")
        print("  Breakdown by regime:")
        print(long_stops["Regime"].value_counts().to_string())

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
    Race-Driver-Stint Fixed-Effects OLS (within-stint demeaning) per compound.
    Removes car performance, driver pace, track and season baseline differences so that
    the slope isolates pure tire degradation f(C, a_t) and sigma isolates lap-to-lap noise.
    """
    grp_keys = ["RaceId", "Driver", "Stint"]
    rows = []
    for comp in DRY_COMPOUNDS:
        sub = df[df["Compound"] == comp].copy()
        stint_sizes = sub.groupby(grp_keys)["LapTime_sec"].transform("count")
        sub = sub[stint_sizes >= min_stint_laps].copy()
        if len(sub) < 5:
            continue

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
    """Compute fuel-corrected tire degradation under raw-clean vs outlier-filtered views."""
    df = clean_green.copy()
    # Fuel correction normalized to empty tank at final lap (TotalRaceLaps):
    # Earlier laps carry (TotalRaceLaps - LapNumber) laps of extra fuel -> subtract fuel weight penalty.
    df["FuelCorrectedLapTime_sec"] = (
        df["LapTime_sec"] - FUEL_EFFECT_SEC_PER_LAP * (df["TotalRaceLaps"] - df["LapNumber"])
    )

    # Within-stint outlier laps (e.g., traffic, damp track, mistakes)
    stint_median = df.groupby(["RaceId", "Driver", "Stint"])["FuelCorrectedLapTime_sec"].transform("median")
    df["StintDev_sec"] = df["FuelCorrectedLapTime_sec"] - stint_median
    df["IsRainOrDampOutlier"] = (df["Rainfall"].astype(bool)) | (df["StintDev_sec"].abs() > 3.0)

    years = f"{df['Year'].min()} + ... + {df['Year'].max()}"
    print("\n" + "=" * 84)
    print(f"3. FUEL-CORRECTED TIRE DEGRADATION (Fuel Burn = -{FUEL_EFFECT_SEC_PER_LAP:.3f} s/lap)")
    print("=" * 84)
    print(f"Sample: {len(df):,} clean green-flag dry laps from {df['RaceId'].nunique()} races ({years})")

    print("\n[A] Simple Pooled OLS — All Clean Green-Flag Laps:")
    print("    (Caution: mixes car speed and track differences)")
    print(fit_pooled_ols(df).round(4).to_string(index=False))

    print("\n[B] Race-Driver-Stint Fixed-Effects OLS — All Clean Green-Flag Laps:")
    print(fit_within_stint_fe_ols(df).round(4).to_string(index=False))

    filt_df = df[~df["IsRainOrDampOutlier"]].copy()
    print(
        f"\n[C] Race-Driver-Stint Fixed-Effects OLS — Outlier-Filtered Laps "
        f"(excluded {int(df['IsRainOrDampOutlier'].sum()):,} laps with |StintDev| > 3s):"
    )
    print(fit_within_stint_fe_ols(filt_df).round(4).to_string(index=False))

    print("\n[D] Per-Year Breakdown (Outlier-Filtered Fixed-Effects OLS — Sanity Check across seasons):")
    for year in sorted(filt_df["Year"].unique()):
        print(f"  -- Year {year} --")
        print(fit_within_stint_fe_ols(filt_df[filt_df["Year"] == year]).round(4).to_string(index=False))

    return df


# ---------------------------------------------------------------------------
# 4. Automated Data Anomaly & Sanity-Check Report
# ---------------------------------------------------------------------------
def report_data_anomalies(
    raw_laps: pd.DataFrame,
    race_status: pd.DataFrame,
    clean_scored: pd.DataFrame,
    races_meta: pd.DataFrame,
) -> None:
    """Detect and print key empirical anomalies found in the 2018-2025 dataset."""
    print("\n" + "=" * 84)
    print("4. DATA ANOMALIES & SANITY-CHECK REPORT (2018-2025)")
    print("=" * 84)

    # 1. Observed multi-status TrackStatus strings
    status_counts = raw_laps["TrackStatusStr"].value_counts()
    print(f"\n[Anomaly Check 1] Top 10 TrackStatus strings across {len(raw_laps):,} raw driver-laps "
          f"({len(status_counts)} distinct):")
    for st, cnt in status_counts.head(10).items():
        print(f"  TrackStatus='{st}': {cnt} driver-laps")

    # 2. Discrepancies between Leader SC/VSC and Any-Driver SC/VSC
    n_diff = int((race_status["SC_VSC_Leader"] != race_status["SC_VSC_AnyDriver"]).sum())
    print(
        f"\n[Anomaly Check 2] Leader vs Any-Driver SC/VSC lap disagreements: {n_diff} of "
        f"{len(race_status):,} race-laps ({100 * n_diff / len(race_status):.1f}%)"
    )

    # 3. Within-stint outliers surviving the green-flag dry filter
    outlier = clean_scored[clean_scored["StintDev_sec"].abs() > 3.0]
    print(
        f"\n[Anomaly Check 3] Clean green-flag laps with |StintDev| > 3.0s: {len(outlier):,} "
        f"of {len(clean_scored):,} ({100 * len(outlier) / len(clean_scored):.1f}%)"
    )
    if not outlier.empty:
        worst = (
            outlier.groupby("RaceId")
            .size()
            .sort_values(ascending=False)
            .head(5)
        )
        print("  Races with most outlier laps (likely damp track on slicks or pace anomalies):")
        print(worst.to_string())

    # 4. Compound distribution per year in clean green dataset
    print("\n[Anomaly Check 4] Clean green-flag dry-compound lap counts by Year:")
    print(pd.crosstab(clean_scored["Year"], clean_scored["Compound"]).to_string())

    # 5. Missing values in core fields of raw_laps
    print("\n[Anomaly Check 5] Missing values in core columns (raw_laps):")
    for col in ["LapTime_sec", "Compound", "TyreLife", "TrackStatusStr", "IsAccurate", "Deleted"]:
        if col in raw_laps.columns:
            n_miss = int(raw_laps[col].isna().sum())
            print(f"  {col:16s}: {n_miss} missing / {len(raw_laps)}")

    # 6. Coverage of auxiliary JSONs per season (older seasons may lack session_info/weather/rcm)
    print("\n[Anomaly Check 6] Races with auxiliary JSON present, by Year:")
    cov = races_meta.groupby("Year").agg(
        Races=("RaceId", "count"),
        SessionInfo=("HasSessionInfoJSON", "sum"),
        Weather=("HasWeatherJSON", "sum"),
        Rcm=("HasRcmJSON", "sum"),
    )
    print(cov.to_string())


def main() -> None:
    raw_laps, race_status, clean_green, races_meta = load_data()
    analyze_track_status_markov(race_status)
    estimate_pit_stop_losses(raw_laps, race_status, clean_green)
    clean_scored = analyze_tire_degradation(clean_green)
    report_data_anomalies(raw_laps, race_status, clean_scored, races_meta)


if __name__ == "__main__":
    main()

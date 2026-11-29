"""
Phase 1: Full-Archive F1 Data Ingestion Pipeline (2018-2025 Seasons).

Zero-rate-limit ingestion via Git partial clone + sparse-checkout
(`git clone --depth 1 --filter=blob:none --no-checkout`) of the public
TracingInsights FastF1 archive (`github.com/TracingInsights/{year}`), fetching
ONLY Race-level metadata and lap JSONs:
  - */Race/session_laptimes.json
  - */Race/weather.json
  - */Race/rcm.json
  - */Race/session_info.json
  - */Race/drivers.json
(Explicitly excludes all heavy *_tel.json, radio/, Practice, Qualifying, and Sprint files.)

Persists structured datasets into ./data/:
  - races_metadata.csv          : One row per race (Year, Circuit, EventName, TotalLaps,
                                  IsDryRace, HasRedFlag, VSC/SC/RedFlag counts, etc.)
  - driver_laps_2018_2025.parquet: All driver-laps across 2018-2025 with weather & status flags
  - race_level_laps_2018_2025.csv: Canonical one-row-per-lap race timeline for Markov modeling
  - track_status_events.csv     : Timestamped FIA track_status transitions per race
  - rcm_events.csv              : Parsed FIA Race Control Messages (SC, VSC, Flags, Penalties)
  - weather_series.csv          : Timestamped race weather telemetry (wT, wR, wTT, wAT, wH, wP)

Usage:
    python src/ingest_and_clean.py
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Iterable

import fastf1
import numpy as np
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "f1_cache"
GIT_ARCHIVE_DIR = CACHE_DIR / "tracinginsights_git"
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_SEASONS: list[int] = list(range(2018, 2026))
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
WET_COMPOUNDS = ("INTERMEDIATE", "WET")

# Normalize historical FIA circuit naming inconsistencies across 2018-2025
CIRCUIT_NAME_ALIASES: dict[str, str] = {
    "Losail": "Lusail",
    "Australian Grand Prix": "Melbourne",
}

SPARSE_PATTERNS: list[str] = [
    "/*/Race/session_laptimes.json",
    "/*/Race/weather.json",
    "/*/Race/rcm.json",
    "/*/Race/session_info.json",
    "/*/Race/drivers.json",
]


def setup_cache(cache_dir: Path = CACHE_DIR) -> Path:
    """Create local cache directory and strictly enable FastF1 cache before any calls."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    return cache_dir


def sync_season_sparse_clone(
    year: int, archive_dir: Path = GIT_ARCHIVE_DIR, refresh: bool = False
) -> Path:
    """
    Shallow partial clone + sparse-checkout of TracingInsights/{year} fetching ONLY the
    5 Race-level JSON files per Grand Prix (no *_tel.json, no Practice/Qualifying/Sprint).
    """
    archive_dir.mkdir(parents=True, exist_ok=True)
    dest = archive_dir / str(year)
    repo_url = f"https://github.com/TracingInsights/{year}.git"

    if not dest.exists():
        print(f"  [Git Sparse-Clone] {year}: cloning {repo_url} (blobless, depth=1)...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                "--quiet",
                repo_url,
                str(dest),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(dest), "sparse-checkout", "init", "--no-cone"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(dest), "sparse-checkout", "set", *SPARSE_PATTERNS],
            check=True,
        )
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet"], check=True)
    else:
        # Ensure sparse patterns are strictly set to the 5 Race files (drops any extra files)
        if refresh:
            subprocess.run(["git", "-C", str(dest), "pull", "--ff-only", "--quiet"], check=True)

    return dest


def _to_numeric_nullable(values: list) -> pd.Series:
    cleaned = [np.nan if v in (None, "None", "", "nan", "NaN") else v for v in values]
    return pd.to_numeric(pd.Series(cleaned), errors="coerce")


def _to_bool_nullable(values: list) -> pd.Series:
    out = []
    for v in values:
        if isinstance(v, bool):
            out.append(v)
        elif v in (None, "None", ""):
            out.append(False)
        elif str(v).strip().lower() in ("true", "1"):
            out.append(True)
        else:
            out.append(False)
    return pd.Series(out, dtype=bool)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_track_status_flags(status_series: pd.Series) -> pd.DataFrame:
    """
    Parse FastF1 TrackStatus strings (including multi-status strings like '1264', '14', '67').
    Codes: '1'=Clear, '2'=Yellow, '4'=Physical SC, '5'=Red Flag, '6'=VSC Deployed, '7'=VSC Ending.
    """
    s = status_series.fillna("").astype(str).str.strip()
    flags = pd.DataFrame(index=status_series.index)
    flags["TrackStatusStr"] = s
    flags["HasGreen"] = s.str.contains("1", regex=False).astype(int)
    flags["HasYellow"] = s.str.contains("2", regex=False).astype(int)
    flags["HasSC"] = s.str.contains("4", regex=False).astype(int)
    flags["HasRed"] = s.str.contains("5", regex=False).astype(int)
    flags["HasVSC"] = (
        s.str.contains("6", regex=False) | s.str.contains("7", regex=False)
    ).astype(int)
    flags["SC_VSC_State"] = (
        s.str.contains("4", regex=False)
        | s.str.contains("6", regex=False)
        | s.str.contains("7", regex=False)
    ).astype(int)
    return flags


def parse_weather_json(weather_path: Path, race_id: str, year: int, circuit: str) -> pd.DataFrame:
    """Parse weather.json into a clean timestamped DataFrame."""
    if not weather_path.exists():
        return pd.DataFrame()
    raw = json.loads(weather_path.read_text(encoding="utf-8"))
    if not raw or "wT" not in raw or len(raw["wT"]) == 0:
        return pd.DataFrame()

    wdf = pd.DataFrame(
        {
            "RaceId": race_id,
            "Year": int(year),
            "Circuit": circuit,
            "wT": _to_numeric_nullable(raw.get("wT", [])),
            "wAT": _to_numeric_nullable(raw.get("wAT", [])),
            "wH": _to_numeric_nullable(raw.get("wH", [])),
            "wP": _to_numeric_nullable(raw.get("wP", [])),
            "wR": _to_bool_nullable(raw.get("wR", [])),
            "wTT": _to_numeric_nullable(raw.get("wTT", [])),
            "wWD": _to_numeric_nullable(raw.get("wWD", [])),
            "wWS": _to_numeric_nullable(raw.get("wWS", [])),
        }
    )
    return wdf.dropna(subset=["wT"]).sort_values("wT").reset_index(drop=True)


def parse_track_status_events(
    session_info: dict,
    race_id: str,
    year: int,
    circuit: str,
    race_start_sec: float | None,
    race_end_sec: float | None,
) -> pd.DataFrame:
    """Extract timestamped FIA track_status transitions from session_info.json."""
    ts = session_info.get("track_status") or {}
    if not isinstance(ts, dict) or not ts.get("Time"):
        return pd.DataFrame()

    df = pd.DataFrame(
        {
            "RaceId": race_id,
            "Year": int(year),
            "Circuit": circuit,
            "Time_sec": _to_numeric_nullable(ts.get("Time", [])),
            "Status": pd.Series(ts.get("Status", [])).astype(str).str.strip(),
            "Message": pd.Series(ts.get("Message", [])).astype(str).str.strip(),
        }
    ).dropna(subset=["Time_sec"]).sort_values("Time_sec").reset_index(drop=True)

    # Mark events occurring during the race window (from slightly before lights-out to race end)
    start_bound = (race_start_sec - 5.0) if pd.notna(race_start_sec) else -np.inf
    end_bound = (race_end_sec + 5.0) if pd.notna(race_end_sec) else np.inf
    df["DuringRace"] = (df["Time_sec"] >= start_bound) & (df["Time_sec"] <= end_bound)
    return df


def count_episodes_from_status_events(ts_df: pd.DataFrame) -> dict[str, int]:
    """
    Count distinct in-race VSC, Physical SC, and Red Flag episodes from timestamped
    FIA track_status events (contiguous spells of status '6', '4', and '5').
    """
    if ts_df.empty:
        return {"NumVSC_Events": 0, "NumSC_Events": 0, "NumRedFlag_Events": 0}

    sub = ts_df[ts_df["DuringRace"]].sort_values("Time_sec")
    statuses = sub["Status"].tolist()

    vsc_cnt = 0
    sc_cnt = 0
    red_cnt = 0
    in_vsc = False
    in_sc = False
    in_red = False

    for st in statuses:
        is_vsc = st in ("6", "7")
        is_sc = st == "4"
        is_red = st == "5"

        if st == "6" and not in_vsc:
            vsc_cnt += 1
            in_vsc = True
        elif not is_vsc:
            in_vsc = False

        if is_sc and not in_sc:
            sc_cnt += 1
            in_sc = True
        elif not is_sc:
            in_sc = False

        if is_red and not in_red:
            red_cnt += 1
            in_red = True
        elif not is_red:
            in_red = False

    return {
        "NumVSC_Events": vsc_cnt,
        "NumSC_Events": sc_cnt,
        "NumRedFlag_Events": red_cnt,
    }


def parse_rcm_json(rcm_path: Path, race_id: str, year: int, circuit: str) -> pd.DataFrame:
    """Parse rcm.json into a structured Race Control Messages DataFrame."""
    if not rcm_path.exists():
        return pd.DataFrame()
    raw = json.loads(rcm_path.read_text(encoding="utf-8"))
    if not raw or "msg" not in raw or len(raw["msg"]) == 0:
        return pd.DataFrame()

    n = len(raw["msg"])
    df = pd.DataFrame(
        {
            "RaceId": race_id,
            "Year": int(year),
            "Circuit": circuit,
            "TimeUTC": pd.Series(raw.get("time", [None] * n)).astype(str),
            "Category": pd.Series(raw.get("cat", [None] * n)).astype(str),
            "Message": pd.Series(raw.get("msg", [None] * n)).astype(str),
            "Status": pd.Series(raw.get("status", [None] * n)).astype(str),
            "Flag": pd.Series(raw.get("flag", [None] * n)).astype(str),
            "Scope": pd.Series(raw.get("scope", [None] * n)).astype(str),
            "Sector": _to_numeric_nullable(raw.get("sector", [None] * n)),
            "DriverNumber": pd.Series(raw.get("dNum", [None] * n)).astype(str),
            "Lap": _to_numeric_nullable(raw.get("lap", [None] * n)),
        }
    )

    msg_upper = df["Message"].str.upper()
    df["IsSCMsg"] = msg_upper.str.contains("SAFETY CAR DEPLOYED", regex=False) & (
        ~msg_upper.str.contains("VIRTUAL SAFETY CAR", regex=False)
    )
    df["IsVSCMsg"] = msg_upper.str.contains("VIRTUAL SAFETY CAR DEPLOYED", regex=False)
    df["IsRedFlagMsg"] = msg_upper.str.contains("RED FLAG", regex=False) | (
        df["Flag"].str.upper() == "RED"
    )
    df["IsPenaltyMsg"] = msg_upper.str.contains("TIME PENALTY", regex=False) | msg_upper.str.contains(
        "STOP/GO PENALTY", regex=False
    )
    return df


def build_race_level_timeline(
    laps_df: pd.DataFrame, ts_events_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Build canonical ONE-ROW-PER-LAP race timeline for Markov modeling.

    Assigns initial 3-state Track Regime per lap:
      0 = Green (including local Yellow '2')
      1 = VSC ('6'/'7' without Physical SC)
      2 = Physical_SC ('4')
    plus RedFlag flag ('5' present) so Phase 2 can perform exact boundary-break handling
    and multi-status lap disambiguation using track_status_events.csv.
    """
    records: list[dict] = []
    race_id = laps_df["RaceId"].iloc[0]
    year = int(laps_df["Year"].iloc[0])
    event = laps_df["EventName"].iloc[0]
    circuit = laps_df["Circuit"].iloc[0]
    total_laps = int(laps_df["TotalLaps"].iloc[0])
    is_dry_race = bool(laps_df["IsDryRace"].iloc[0])

    # Pre-extract timestamped status array for lap-interval lookup
    has_ts = not ts_events_df.empty
    if has_ts:
        ts_times = ts_events_df["Time_sec"].to_numpy(dtype=float)
        ts_codes = ts_events_df["Status"].to_numpy(dtype=str)

    for lap_num, lap_grp in laps_df.groupby("LapNumber", sort=True):
        pos_valid = lap_grp.dropna(subset=["Position"]).sort_values("Position")
        leader_row = pos_valid.iloc[0] if not pos_valid.empty else lap_grp.iloc[0]

        lap_start = leader_row["LapStartTime_sec"]
        lap_end = leader_row["Time_sec"]

        # Exact ordered status sequence during leader's lap window from track_status_events
        ts_seq_str = ""
        if has_ts and pd.notna(lap_start) and pd.notna(lap_end) and lap_end >= lap_start:
            # Find state active at lap_start plus all transitions inside (lap_start, lap_end]
            idx_before = np.searchsorted(ts_times, lap_start, side="right") - 1
            active_codes: list[str] = []
            if idx_before >= 0:
                active_codes.append(ts_codes[idx_before])
            in_win = (ts_times > lap_start) & (ts_times <= lap_end)
            active_codes.extend(ts_codes[in_win].tolist())
            # Deduplicate consecutive identical codes
            dedup: list[str] = []
            for c in active_codes:
                if not dedup or dedup[-1] != c:
                    dedup.append(c)
            ts_seq_str = "->".join(dedup)

        unique_statuses = sorted(lap_grp["TrackStatusStr"].dropna().unique().tolist())

        # Leader-anchored regime (priority: RedFlag tracked separately; SC > VSC > Green)
        has_red_any = int(lap_grp["HasRed"].max())
        has_sc_leader = int(leader_row["HasSC"])
        has_vsc_leader = int(leader_row["HasVSC"])
        if has_sc_leader:
            regime_leader = 2
        elif has_vsc_leader:
            regime_leader = 1
        else:
            regime_leader = 0

        # Any-driver regime (cross-check)
        has_sc_any = int(lap_grp["HasSC"].max())
        has_vsc_any = int(lap_grp["HasVSC"].max())
        if has_sc_any:
            regime_any = 2
        elif has_vsc_any:
            regime_any = 1
        else:
            regime_any = 0

        records.append(
            {
                "RaceId": race_id,
                "Year": year,
                "EventName": event,
                "Circuit": circuit,
                "TotalLaps": total_laps,
                "LapNumber": int(lap_num),
                "NormalizedLap": float(lap_num) / float(total_laps) if total_laps > 0 else np.nan,
                "IsDryRace": is_dry_race,
                "LeaderDriver": leader_row["Driver"],
                "LeaderLapStart_sec": lap_start,
                "LeaderLapEnd_sec": lap_end,
                "LeaderTrackStatus": leader_row["TrackStatusStr"],
                "LeaderStatusSequence": ts_seq_str,
                "UniqueTrackStatuses": "|".join(unique_statuses),
                "Regime3_Leader": regime_leader,
                "Regime3_AnyDriver": regime_any,
                "SC_VSC_Leader": int(regime_leader > 0),
                "SC_VSC_AnyDriver": int(regime_any > 0),
                "HasRed_Leader": int(leader_row["HasRed"]),
                "HasRed_AnyDriver": has_red_any,
                "IsWetLap_Any": bool(lap_grp["is_wet_lap"].any()),
                "NumDriversOnLap": int(len(lap_grp)),
            }
        )

    return pd.DataFrame(records).sort_values("LapNumber").reset_index(drop=True)


def ingest_single_race(year: int, race_dir: Path) -> dict | None:
    """Ingest all 5 JSON files for a single Race folder."""
    event_folder_name = race_dir.parent.name
    laptimes_path = race_dir / "session_laptimes.json"
    info_path = race_dir / "session_info.json"
    weather_path = race_dir / "weather.json"
    rcm_path = race_dir / "rcm.json"
    drivers_path = race_dir / "drivers.json"

    if not laptimes_path.exists():
        return {"skipped": True, "reason": "missing session_laptimes.json", "Year": year, "EventName": event_folder_name}

    raw_laps = json.loads(laptimes_path.read_text(encoding="utf-8"))
    if not raw_laps or "lap" not in raw_laps or len(raw_laps["lap"]) == 0:
        return {"skipped": True, "reason": "empty session_laptimes.json", "Year": year, "EventName": event_folder_name}

    session_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    meeting = (session_info.get("session_info") or {}).get("Meeting") or {}
    event_name = meeting.get("Name") or event_folder_name
    raw_circuit = (meeting.get("Circuit") or {}).get("ShortName") or meeting.get("Location") or event_folder_name
    circuit = CIRCUIT_NAME_ALIASES.get(raw_circuit, raw_circuit)
    location = meeting.get("Location") or ""
    country = (meeting.get("Country") or {}).get("Name") or ""
    start_date = (session_info.get("session_info") or {}).get("StartDate") or ""
    round_num = meeting.get("Number")
    session_start_sec = session_info.get("session_start_time")
    session_start_sec = float(session_start_sec) if session_start_sec not in (None, "None", "") else np.nan

    race_id = f"{year}_{_slugify(event_name)}"

    # Core lap DataFrame
    lap_time_sec = _to_numeric_nullable(raw_laps["time"])
    pit_in_sec = _to_numeric_nullable(raw_laps["pin"])
    pit_out_sec = _to_numeric_nullable(raw_laps["pout"])
    lap_start_sec = _to_numeric_nullable(raw_laps["lST"])
    ses_time_sec = _to_numeric_nullable(raw_laps["sesT"])
    lap_num_ser = _to_numeric_nullable(raw_laps["lap"])

    n_rows = len(lap_num_ser)
    df = pd.DataFrame(
        {
            "RaceId": race_id,
            "Year": int(year),
            "EventName": event_name,
            "Circuit": circuit,
            "Driver": pd.Series(raw_laps["drv"]).astype(str),
            "Team": pd.Series(raw_laps["team"]).astype(str),
            "LapNumber": lap_num_ser.astype("Int64"),
            "LapTime_sec": lap_time_sec,
            "Compound": pd.Series(raw_laps["compound"]).replace({"None": np.nan, "": np.nan}),
            "TyreLife": _to_numeric_nullable(raw_laps["life"]),
            "PitInTime_sec": pit_in_sec,
            "PitOutTime_sec": pit_out_sec,
            "TrackStatus": pd.Series(raw_laps["status"]).astype(str),
            "IsAccurate": _to_bool_nullable(raw_laps["iacc"]),
            "Deleted": _to_bool_nullable(raw_laps["del"]),
            "Stint": _to_numeric_nullable(raw_laps["stint"]),
            "Position": _to_numeric_nullable(raw_laps["pos"]),
            "LapStartTime_sec": lap_start_sec,
            "Time_sec": ses_time_sec,
            "FreshTyre": _to_bool_nullable(raw_laps["fresh"]),
            "wR_lap": _to_bool_nullable(raw_laps["wR"]) if "wR" in raw_laps else pd.Series([False] * n_rows),
            "TrackTemp": _to_numeric_nullable(raw_laps["wTT"]) if "wTT" in raw_laps else pd.Series([np.nan] * n_rows),
            "AirTemp": _to_numeric_nullable(raw_laps["wAT"]) if "wAT" in raw_laps else pd.Series([np.nan] * n_rows),
        }
    )

    completed_laps = int(df["LapNumber"].max()) if df["LapNumber"].notna().any() else 0
    total_laps_info = session_info.get("total_laps")
    total_laps_info = int(total_laps_info) if total_laps_info not in (None, "None", "", 0) else np.nan
    total_laps = int(total_laps_info) if pd.notna(total_laps_info) and total_laps_info >= completed_laps else completed_laps
    if total_laps <= 0:
        total_laps = max(completed_laps, 1)

    df["TotalLaps"] = total_laps
    df["CompletedLaps"] = completed_laps
    df["NormalizedLap"] = df["LapNumber"].astype(float) / float(total_laps)

    # Parse TrackStatus flags
    status_flags = parse_track_status_flags(df["TrackStatus"])
    df = pd.concat([df, status_flags], axis=1)

    # Determine race time window for weather and track_status alignment
    race_start_est = (
        session_start_sec
        if pd.notna(session_start_sec)
        else float(df["LapStartTime_sec"].min())
        if df["LapStartTime_sec"].notna().any()
        else np.nan
    )
    race_end_est = float(df["Time_sec"].max()) if df["Time_sec"].notna().any() else np.nan

    # Parse weather.json and merge wR_weather onto each lap via nearest LapStartTime
    weather_df = parse_weather_json(weather_path, race_id, year, circuit)
    df["wR_weather"] = False
    weather_rain_session = False
    weather_rain_during_race = False
    if not weather_df.empty:
        weather_rain_session = bool(weather_df["wR"].any())
        if pd.notna(race_start_est) and pd.notna(race_end_est):
            in_race_w = weather_df[
                (weather_df["wT"] >= race_start_est - 60.0) & (weather_df["wT"] <= race_end_est + 60.0)
            ]
            weather_rain_during_race = bool(in_race_w["wR"].any()) if not in_race_w.empty else weather_rain_session
        else:
            weather_rain_during_race = weather_rain_session

        valid_lst = df["LapStartTime_sec"].notna()
        if valid_lst.any():
            left = df.loc[valid_lst, ["LapStartTime_sec"]].reset_index().sort_values("LapStartTime_sec")
            merged_w = pd.merge_asof(
                left,
                weather_df[["wT", "wR"]].rename(columns={"wR": "wR_w"}),
                left_on="LapStartTime_sec",
                right_on="wT",
                direction="nearest",
            ).set_index("index")
            df.loc[merged_w.index, "wR_weather"] = merged_w["wR_w"].fillna(False).astype(bool)

    # Unified lap-level wet indicator
    is_wet_compound = df["Compound"].isin(WET_COMPOUNDS)
    df["is_wet_lap"] = df["wR_lap"] | df["wR_weather"] | is_wet_compound

    # Race-level dry/wet classification
    wet_comp_lap_cnt = int(is_wet_compound.sum())
    has_wet_compound = wet_comp_lap_cnt > 0
    lap_rain_any = bool(df["wR_lap"].any())
    is_dry_race = (not has_wet_compound) and (not weather_rain_during_race) and (not lap_rain_any)
    df["IsDryRace"] = is_dry_race

    # Parse timestamped track_status events & RCM
    ts_events_df = parse_track_status_events(
        session_info, race_id, year, circuit, race_start_est, race_end_est
    )
    rcm_df = parse_rcm_json(rcm_path, race_id, year, circuit)

    # Red flag presence (either in TrackStatus string or in-race track_status events)
    has_red_in_laps = bool((df["HasRed"] == 1).any())
    has_red_in_ts = (
        bool(((ts_events_df["DuringRace"]) & (ts_events_df["Status"] == "5")).any())
        if not ts_events_df.empty
        else False
    )
    has_red_flag = has_red_in_laps or has_red_in_ts
    df["HasRedFlag"] = has_red_flag

    # Driver count from drivers.json (fallback to unique drv)
    num_drivers_json = np.nan
    if drivers_path.exists():
        dr_raw = json.loads(drivers_path.read_text(encoding="utf-8"))
        if isinstance(dr_raw, dict) and isinstance(dr_raw.get("drivers"), list):
            num_drivers_json = len(dr_raw["drivers"])

    # Build canonical race-level timeline
    race_timeline = build_race_level_timeline(df, ts_events_df)

    # Episode counts from timestamped track_status events (with lap-timeline fallback if session_info.json missing)
    if not ts_events_df.empty:
        ep_counts = count_episodes_from_status_events(ts_events_df)
    else:
        reg = race_timeline["Regime3_Leader"].to_numpy(dtype=int)
        red = race_timeline["HasRed_AnyDriver"].to_numpy(dtype=int)
        ep_counts = {
            "NumVSC_Events": int(sum((reg[i] == 1) and (i == 0 or reg[i - 1] != 1) for i in range(len(reg)))),
            "NumSC_Events": int(sum((reg[i] == 2) and (i == 0 or reg[i - 1] != 2) for i in range(len(reg)))),
            "NumRedFlag_Events": int(sum((red[i] == 1) and (i == 0 or red[i - 1] != 1) for i in range(len(red)))),
        }
    rcm_vsc_cnt = int(rcm_df["IsVSCMsg"].sum()) if not rcm_df.empty else 0
    rcm_sc_cnt = int(rcm_df["IsSCMsg"].sum()) if not rcm_df.empty else 0
    rcm_red_cnt = int(rcm_df["IsRedFlagMsg"].sum()) if not rcm_df.empty else 0

    meta = {
        "RaceId": race_id,
        "Year": int(year),
        "RoundNumber": round_num,
        "StartDate": start_date,
        "EventName": event_name,
        "Circuit": circuit,
        "Location": location,
        "Country": country,
        "TotalLaps_Info": total_laps_info,
        "CompletedLaps": completed_laps,
        "TotalLaps": total_laps,
        "IsShortOrAbortedRace": bool(completed_laps < 10 or (pd.notna(total_laps_info) and completed_laps < 0.5 * total_laps_info)),
        "SessionStartTime_sec": race_start_est,
        "NumDrivers": int(df["Driver"].nunique()),
        "NumDrivers_JSON": num_drivers_json,
        "NumDriverLaps": int(len(df)),
        "HasWeatherJSON": bool(not weather_df.empty),
        "HasRcmJSON": bool(not rcm_df.empty),
        "HasSessionInfoJSON": bool(bool(session_info)),
        "IsDryRace": is_dry_race,
        "HasWetCompoundLap": has_wet_compound,
        "WetCompoundLapCount": wet_comp_lap_cnt,
        "WeatherRainDuringRace": weather_rain_during_race,
        "WeatherRainSession": weather_rain_session,
        "LapRainAny": lap_rain_any,
        "HasRedFlag": has_red_flag,
        "NumVSC_Events": ep_counts["NumVSC_Events"],
        "NumSC_Events": ep_counts["NumSC_Events"],
        "NumRedFlag_Events": ep_counts["NumRedFlag_Events"],
        "RCM_VSC_Deployed": rcm_vsc_cnt,
        "RCM_SC_Deployed": rcm_sc_cnt,
        "RCM_RedFlag_Msgs": rcm_red_cnt,
        "VSC_Laps_Leader": int((race_timeline["Regime3_Leader"] == 1).sum()),
        "SC_Laps_Leader": int((race_timeline["Regime3_Leader"] == 2).sum()),
        "RedFlag_Laps_Any": int((race_timeline["HasRed_AnyDriver"] == 1).sum()),
    }

    return {
        "skipped": False,
        "meta": meta,
        "driver_laps": df,
        "race_timeline": race_timeline,
        "ts_events": ts_events_df,
        "rcm_events": rcm_df,
        "weather": weather_df,
    }


def run_full_ingestion(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    cache_dir: Path = CACHE_DIR,
    archive_dir: Path = GIT_ARCHIVE_DIR,
    data_dir: Path = DATA_DIR,
) -> dict[str, pd.DataFrame]:
    """Run Phase 1 full-archive ingestion across all requested seasons (default: 2018-2025)."""
    logging.getLogger("fastf1").setLevel(logging.WARNING)
    setup_cache(cache_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    seasons_list = list(seasons)
    print("=" * 88)
    print(f"PHASE 1: FULL-ARCHIVE INGESTION ({min(seasons_list)}-{max(seasons_list)}) VIA GIT SPARSE-CHECKOUT")
    print("=" * 88)

    meta_rows: list[dict] = []
    skipped_rows: list[dict] = []
    all_driver_laps: list[pd.DataFrame] = []
    all_race_timelines: list[pd.DataFrame] = []
    all_ts_events: list[pd.DataFrame] = []
    all_rcm_events: list[pd.DataFrame] = []
    all_weather: list[pd.DataFrame] = []

    for year in seasons_list:
        season_dir = sync_season_sparse_clone(year, archive_dir=archive_dir)
        race_dirs = sorted(season_dir.glob("*/Race"))
        ingested_yr = 0
        for rdir in race_dirs:
            res = ingest_single_race(year, rdir)
            if res is None:
                continue
            if res["skipped"]:
                skipped_rows.append(res)
                continue
            meta_rows.append(res["meta"])
            all_driver_laps.append(res["driver_laps"])
            all_race_timelines.append(res["race_timeline"])
            if not res["ts_events"].empty:
                all_ts_events.append(res["ts_events"])
            if not res["rcm_events"].empty:
                all_rcm_events.append(res["rcm_events"])
            if not res["weather"].empty:
                all_weather.append(res["weather"])
            ingested_yr += 1
        print(f"  [Season {year}] Ingested {ingested_yr} races (found {len(race_dirs)} Race folders)")

    races_meta = pd.DataFrame(meta_rows).sort_values(["Year", "StartDate", "EventName"]).reset_index(drop=True)
    # Assign chronological race index within each season if RoundNumber is missing
    races_meta["ChronologicalRound"] = races_meta.groupby("Year").cumcount() + 1

    driver_laps = pd.concat(all_driver_laps, ignore_index=True)
    race_timelines = pd.concat(all_race_timelines, ignore_index=True)
    ts_events = pd.concat(all_ts_events, ignore_index=True) if all_ts_events else pd.DataFrame()
    rcm_events = pd.concat(all_rcm_events, ignore_index=True) if all_rcm_events else pd.DataFrame()
    weather_all = pd.concat(all_weather, ignore_index=True) if all_weather else pd.DataFrame()

    # Persist outputs
    meta_path = data_dir / "races_metadata.csv"
    laps_parquet_path = data_dir / "driver_laps_2018_2025.parquet"
    timeline_path = data_dir / "race_level_laps_2018_2025.csv"
    ts_path = data_dir / "track_status_events.csv"
    rcm_path = data_dir / "rcm_events.csv"
    weather_path = data_dir / "weather_series.csv"

    races_meta.to_csv(meta_path, index=False)
    driver_laps.to_parquet(laps_parquet_path, index=False)
    race_timelines.to_csv(timeline_path, index=False)
    ts_events.to_csv(ts_path, index=False)
    rcm_events.to_csv(rcm_path, index=False)
    weather_all.to_csv(weather_path, index=False)

    print_ingestion_audit(races_meta, driver_laps, race_timelines, skipped_rows)

    print("\n[Saved Datasets]")
    for p in [meta_path, laps_parquet_path, timeline_path, ts_path, rcm_path, weather_path]:
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  {p.name:34s} ({size_mb:6.2f} MB) -> {p}")

    return {
        "races_meta": races_meta,
        "driver_laps": driver_laps,
        "race_timelines": race_timelines,
        "ts_events": ts_events,
        "rcm_events": rcm_events,
        "weather": weather_all,
    }


def print_ingestion_audit(
    races_meta: pd.DataFrame,
    driver_laps: pd.DataFrame,
    race_timelines: pd.DataFrame,
    skipped_rows: list[dict],
) -> None:
    """Print comprehensive Phase 1 ingestion audit report."""
    print("\n" + "=" * 88)
    print("PHASE 1 INGESTION AUDIT SUMMARY (2018-2025)")
    print("=" * 88)

    total_races = len(races_meta)
    dry_races = int(races_meta["IsDryRace"].sum())
    wet_races = total_races - dry_races
    red_flag_races = int(races_meta["HasRedFlag"].sum())
    short_races = int(races_meta["IsShortOrAbortedRace"].sum())

    train_races = races_meta[races_meta["Year"] <= 2023]
    test_races = races_meta[races_meta["Year"] >= 2024]

    print(f"Total Races Ingested       : {total_races}  (Skipped: {len(skipped_rows)})")
    print(f"  Train Split (2018-2023)  : {len(train_races)} races ({int(train_races['IsDryRace'].sum())} Dry / {int((~train_races['IsDryRace']).sum())} Wet-Mixed)")
    print(f"  Test  Split (2024-2025)  : {len(test_races)} races ({int(test_races['IsDryRace'].sum())} Dry / {int((~test_races['IsDryRace']).sum())} Wet-Mixed)")
    print(f"Dry vs. Wet/Mixed Races    : {dry_races} Dry ({100*dry_races/total_races:.1f}%) | {wet_races} Wet/Mixed ({100*wet_races/total_races:.1f}%)")
    print(f"Races with Red Flag ('5')  : {red_flag_races} ({int(races_meta['NumRedFlag_Events'].sum())} Red Flag episodes)")
    print(f"Short / Aborted Races      : {short_races}")
    print(f"Unique Circuits            : {races_meta['Circuit'].nunique()}")
    print(f"Total Driver-Laps          : {len(driver_laps):,}")
    print(f"Total Race-Level Laps      : {len(race_timelines):,}")
    print(
        f"Total VSC Events (ts/RCM)  : {int(races_meta['NumVSC_Events'].sum())} (track_status) "
        f"| {int(races_meta['RCM_VSC_Deployed'].sum())} (RCM deployed msgs)"
    )
    print(
        f"Total SC  Events (ts/RCM)  : {int(races_meta['NumSC_Events'].sum())} (track_status) "
        f"| {int(races_meta['RCM_SC_Deployed'].sum())} (RCM deployed msgs)"
    )
    print(
        f"Race-Level Regime Laps     : Green={(race_timelines['Regime3_Leader']==0).sum():,} | "
        f"VSC={(race_timelines['Regime3_Leader']==1).sum():,} | "
        f"Physical_SC={(race_timelines['Regime3_Leader']==2).sum():,} | "
        f"RedFlag(any)={(race_timelines['HasRed_AnyDriver']==1).sum():,}"
    )

    # Per-season breakdown table
    season_summary = (
        races_meta.groupby("Year")
        .agg(
            Races=("RaceId", "count"),
            Dry=("IsDryRace", "sum"),
            Wet=("IsDryRace", lambda s: int((~s).sum())),
            RedFlagRaces=("HasRedFlag", "sum"),
            VSC_Events=("NumVSC_Events", "sum"),
            SC_Events=("NumSC_Events", "sum"),
            VSC_Laps=("VSC_Laps_Leader", "sum"),
            SC_Laps=("SC_Laps_Leader", "sum"),
            DriverLaps=("NumDriverLaps", "sum"),
        )
        .reset_index()
    )
    print("\n[Per-Season Breakdown]")
    print(season_summary.to_string(index=False))

    # Schema completeness check
    print("\n[Auxiliary JSON Completeness]")
    print(f"  session_info.json present: {int(races_meta['HasSessionInfoJSON'].sum())}/{total_races}")
    print(f"  weather.json      present: {int(races_meta['HasWeatherJSON'].sum())}/{total_races}")
    print(f"  rcm.json          present: {int(races_meta['HasRcmJSON'].sum())}/{total_races}")

    # Clean dry-green driver-lap count preview (for Phase 2 readiness)
    clean_dry_mask = (
        (driver_laps["LapNumber"] > 1)
        & driver_laps["PitInTime_sec"].isna()
        & driver_laps["PitOutTime_sec"].isna()
        & (driver_laps["TrackStatusStr"] == "1")
        & driver_laps["IsAccurate"]
        & (~driver_laps["Deleted"])
        & driver_laps["Compound"].isin(DRY_COMPOUNDS)
        & (~driver_laps["is_wet_lap"])
        & driver_laps["LapTime_sec"].notna()
        & driver_laps["TyreLife"].notna()
    )
    print(f"\n[Phase 2 Readiness] Weather-clean green-flag dry-compound laps: {int(clean_dry_mask.sum()):,}")
    print("  Breakdown by Compound:")
    print(driver_laps.loc[clean_dry_mask, "Compound"].value_counts().to_string())

    if short_races > 0:
        print("\n[Flagged Short / Aborted Races]")
        print(
            races_meta.loc[
                races_meta["IsShortOrAbortedRace"],
                ["Year", "EventName", "Circuit", "CompletedLaps", "TotalLaps_Info", "IsDryRace", "HasRedFlag"],
            ].to_string(index=False)
        )

    if skipped_rows:
        print("\n[Skipped Races]")
        print(pd.DataFrame(skipped_rows).to_string(index=False))

    # Top circuits by SC/VSC rate (preview for Phase 3 Circuit Tiers)
    circuit_stats = (
        races_meta[~races_meta["IsShortOrAbortedRace"]]
        .groupby("Circuit")
        .agg(
            Races=("RaceId", "count"),
            DryRaces=("IsDryRace", "sum"),
            Total_SC=("NumSC_Events", "sum"),
            Total_VSC=("NumVSC_Events", "sum"),
            SC_per_Race=("NumSC_Events", "mean"),
            SC_or_VSC_per_Race=("NumSC_Events", lambda s: 0.0),
        )
        .reset_index()
    )
    circuit_stats["SC_or_VSC_per_Race"] = (
        circuit_stats["Total_SC"] + circuit_stats["Total_VSC"]
    ) / circuit_stats["Races"]
    circuit_stats = circuit_stats.sort_values(["SC_or_VSC_per_Race", "Races"], ascending=[False, False])
    print("\n[Top 10 Highest-Disruption Circuits & Bottom 5 Lowest-Disruption Circuits (min 3 races)]")
    c3 = circuit_stats[circuit_stats["Races"] >= 3]
    print("  -- Highest SC+VSC / Race --")
    print(c3.head(10).round(2).to_string(index=False))
    print("  -- Lowest SC+VSC / Race --")
    print(c3.tail(5).round(2).to_string(index=False))


if __name__ == "__main__":
    run_full_ingestion()

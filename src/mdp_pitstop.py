"""
Processo de Decisão de Markov (MDP) de Horizonte Finito para Estratégia de Pit Stop na F1
e Validação Out-of-Sample (Treino: 2018-2023 -> Teste: 2024-2025).

Componentes implementados:
  1. Estimação estritamente no conjunto de treino (2018-2023):
       - Cadeia de Markov de 3 estados para regime de pista: Verde (0), VSC (1), SC Físico (2)
       - Perda líquida de pit stop por regime (Verde, VSC, SC) e por circuito (com shrinkage)
       - Ritmo base relativo e degradação por composto (SOFT, MEDIUM, HARD) via Efeitos Fixos
         Bidirecionais (Two-Way FE: Corrida-Piloto + Corrida-Volta), absorvendo combustível
         e evolução de pista sem assumir taxa fixa
       - Janela operacional / cliff empírico (percentil 95 de TyreLife por composto)
  2. Solver do MDP por Indução Retroativa (Equação de Bellman em horizonte finito T):
       - Estado: (t, composto, idade_pneu, regime_pista, cumpriu_regra_2_compostos)
       - Ações: STAY ou PIT para {SOFT, MEDIUM, HARD}
       - Restrição FIA: penalidade terminal se terminar sem usar >= 2 compostos secos distintos
  3. Validação Out-of-Sample & Contrafactual em 2024-2025 (corridas secas sem bandeira vermelha):
       - Compara MDP Estocástico (3 regimes), MDP Determinístico (ignora SC/VSC),
         Heurística Fixa 1 Parada, Heurística Fixa 2 Paradas e Estratégias Reais Observadas
  4. Gráficos salvos em graficos/:
       - mdp_politica_otima.png       (mapas de decisão Volta x Idade em Verde / VSC / SC)
       - mdp_backtest_2024_2025.png   (desempenho out-of-sample nas corridas de 2024-2025)
       - mdp_estudo_caso_e_mc.png     (validação Monte Carlo + estudo de caso real)

Uso:
    python src/mdp_pitstop.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
GRAFICOS_DIR = PROJECT_ROOT / "graficos"

COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
COMP_IDX = {c: i for i, c in enumerate(COMPOUNDS)}
REGIMES = ("Verde", "VSC", "SC Físico")
ACTIONS = ("STAY", "PIT_SOFT", "PIT_MEDIUM", "PIT_HARD")

TRAIN_MAX_YEAR = 2023
TEST_MIN_YEAR = 2024
CLIFF_QUAD_PENALTY = 0.05  # s / lap^2 acima do percentil 95 empírico de TyreLife
FIA_DQ_PENALTY = 1e6       # Penalidade terminal por não usar >= 2 compostos secos
FUEL_FILTER_APPROX = 0.055 # Apenas para filtro de outliers dentro do stint


@dataclass
class MDPParams:
    """Parâmetros empíricos estimados no conjunto de treino (2018-2023)."""

    P_global: np.ndarray                 # (3, 3) transição Verde/VSC/SC
    pit_loss_global: np.ndarray          # (3,) perda líquida de pit em [Verde, VSC, SC]
    vsc_discount_ratio: float            # L_VSC / L_Green
    sc_discount_ratio: float             # L_SC / L_Green
    base_pace: np.ndarray                # (3,) offset de ritmo na idade 1 [S, M, H] (ref M=0)
    deg_slope_global: np.ndarray         # (3,) degradação linear global [S, M, H] (s/volta)
    cliff_age_global: np.ndarray         # (3,) idade limite empírica (p85 de stints) [S, M, H]
    lap_noise_sigma: float               # desvio-padrão residual volta a volta (s)
    circuit_pit_loss_green: dict[str, float]
    circuit_deg_slopes: dict[str, np.ndarray]
    circuit_cliff_age: dict[str, np.ndarray]
    circuit_P: dict[str, np.ndarray]


# ---------------------------------------------------------------------------
# 1. Carregamento e Estimação Estrita no Treino (2018-2023)
# ---------------------------------------------------------------------------
def load_datasets(
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_laps = pd.read_parquet(data_dir / "driver_laps_2018_2025.parquet")
    raw_laps = raw_laps.dropna(subset=["LapNumber"]).copy()
    raw_laps["LapNumber"] = raw_laps["LapNumber"].astype(int)
    raw_laps["Rainfall"] = raw_laps["is_wet_lap"].astype(bool)

    race_status = pd.read_csv(
        data_dir / "race_level_laps_2018_2025.csv",
        dtype={"LeaderTrackStatus": str, "UniqueTrackStatuses": str},
    )
    race_status["LapNumber"] = race_status["LapNumber"].astype(int)
    races_meta = pd.read_csv(data_dir / "races_metadata.csv")
    return raw_laps, race_status, races_meta


def estimate_3state_markov(
    race_status: pd.DataFrame,
    state_col: str = "Regime3_Leader",
) -> tuple[np.ndarray, np.ndarray]:
    """Estima contagens e matriz de transição MLE 3x3 (Verde, VSC, SC) sem cruzar corridas."""
    counts = np.zeros((3, 3), dtype=float)
    sub = race_status[race_status["HasRed_AnyDriver"] == 0]
    for _, grp in sub.groupby("RaceId", sort=False):
        grp = grp.sort_values("LapNumber")
        s = grp[state_col].to_numpy(dtype=int)
        laps = grp["LapNumber"].to_numpy(dtype=int)
        ok = laps[1:] == laps[:-1] + 1
        np.add.at(counts, (s[:-1][ok], s[1:][ok]), 1.0)
    row_sums = counts.sum(axis=1, keepdims=True)
    P = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)
    return counts, P


def estimate_pit_losses_3state(
    raw_laps: pd.DataFrame,
    race_status: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Estima a perda líquida de pit stop por regime (Verde, VSC, SC) comparando
    (T_in + T_out) com a mediana dos carros que não pararam nas mesmas voltas.
    Também estima a perda em bandeira verde específica por circuito (com shrinkage).
    """
    rs = race_status.set_index(["RaceId", "LapNumber"])
    reg_map = rs["Regime3_AnyDriver"].to_dict()
    red_map = rs["HasRed_AnyDriver"].to_dict()

    non_pit = raw_laps[
        raw_laps["PitInTime_sec"].isna()
        & raw_laps["PitOutTime_sec"].isna()
        & raw_laps["LapTime_sec"].notna()
    ]
    field_med = non_pit.groupby(["RaceId", "LapNumber"])["LapTime_sec"].median().to_dict()
    field_cnt = non_pit.groupby(["RaceId", "LapNumber"])["LapTime_sec"].count().to_dict()

    records: list[dict] = []
    for (rid, _), grp in raw_laps.groupby(["RaceId", "Driver"], sort=False):
        grp = grp.sort_values("LapNumber")
        by_lap = grp.set_index("LapNumber", drop=False)
        in_laps = grp[grp["PitInTime_sec"].notna()]
        for _, in_r in in_laps.iterrows():
            k = int(in_r["LapNumber"])
            if (k + 1) not in by_lap.index:
                continue
            out_r = by_lap.loc[k + 1]
            if isinstance(out_r, pd.DataFrame):
                out_r = out_r.iloc[0]
            if pd.isna(in_r["LapTime_sec"]) or pd.isna(out_r["LapTime_sec"]):
                continue
            if red_map.get((rid, k), 0) == 1 or red_map.get((rid, k + 1), 0) == 1:
                continue
            dur = (
                float(out_r["PitOutTime_sec"] - in_r["PitInTime_sec"])
                if pd.notna(out_r["PitOutTime_sec"]) and pd.notna(in_r["PitInTime_sec"])
                else np.nan
            )
            if pd.notna(dur) and dur > 45.0:
                continue
            if float(out_r["LapTime_sec"]) >= 160.0:
                continue  # Exclui volta de agrupamento na fila do Safety Car (SC pick-up)

            r_in = reg_map.get((rid, k), 0)
            r_out = reg_map.get((rid, k + 1), 0)
            if r_in != r_out:
                continue  # Mantém paradas puras no mesmo regime (in-lap e out-lap)

            m1, m2 = field_med.get((rid, k), np.nan), field_med.get((rid, k + 1), np.nan)
            c1, c2 = field_cnt.get((rid, k), 0), field_cnt.get((rid, k + 1), 0)
            if pd.isna(m1) or pd.isna(m2) or c1 < 3 or c2 < 3:
                continue

            loss = float(in_r["LapTime_sec"] + out_r["LapTime_sec"] - (m1 + m2))
            if -5.0 <= loss <= 40.0:
                records.append(
                    {
                        "Circuit": in_r["Circuit"],
                        "Regime": int(r_in),
                        "Loss": loss,
                    }
                )

    pdf = pd.DataFrame(records)
    global_loss = np.array(
        [
            float(pdf[pdf["Regime"] == r]["Loss"].median())
            for r in (0, 1, 2)
        ],
        dtype=float,
    )

    # Perda em verde por circuito com shrinkage bayesiano (prior weight = 20 paradas)
    prior_n = 20.0
    green_pdf = pdf[pdf["Regime"] == 0]
    circuit_loss: dict[str, float] = {}
    for circ, sub in green_pdf.groupby("Circuit"):
        n_c = float(len(sub))
        med_c = float(sub["Loss"].median())
        circuit_loss[str(circ)] = (n_c * med_c + prior_n * global_loss[0]) / (n_c + prior_n)

    return global_loss, circuit_loss


def fit_twoway_fe_tire_model(
    clean_green: pd.DataFrame,
    n_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Regressão com Efeitos Fixos Bidirecionais (Corrida-Piloto + Corrida-Volta) por
    projeções alternadas:
      LapTime_{r,d,t} = mu_{r,d} + delta_{r,t} + alpha_S * I_S + alpha_H * I_H
                        + b_S * (a-1)*I_S + b_M * (a-1)*I_M + b_H * (a-1)*I_H + eps

    Absorve de forma não-paramétrica tanto a velocidade do carro/piloto quanto a queima
    de combustível e evolução de pista ao longo das voltas.
    """
    df = clean_green.copy()
    is_s = (df["Compound"] == "SOFT").to_numpy(dtype=float)
    is_m = (df["Compound"] == "MEDIUM").to_numpy(dtype=float)
    is_h = (df["Compound"] == "HARD").to_numpy(dtype=float)
    age_m1 = df["TyreLife"].to_numpy(dtype=float) - 1.0

    Z = np.column_stack(
        [
            is_s,
            is_h,
            is_s * age_m1,
            is_m * age_m1,
            is_h * age_m1,
            df["LapTime_sec"].to_numpy(dtype=float),
        ]
    )

    g1 = df.groupby(["RaceId", "Driver"]).ngroup().to_numpy()
    g2 = df.groupby(["RaceId", "LapNumber"]).ngroup().to_numpy()
    n1, n2 = int(g1.max()) + 1, int(g2.max()) + 1
    c1 = np.bincount(g1, minlength=n1)
    c2 = np.bincount(g2, minlength=n2)

    for _ in range(n_iter):
        for j in range(Z.shape[1]):
            Z[:, j] -= (np.bincount(g1, weights=Z[:, j], minlength=n1) / c1)[g1]
            Z[:, j] -= (np.bincount(g2, weights=Z[:, j], minlength=n2) / c2)[g2]

    X, y = Z[:, :5], Z[:, 5]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma = float(np.std(resid))

    base_pace = np.array([beta[0], 0.0, beta[1]], dtype=float)
    deg_slopes = np.array([beta[2], beta[3], beta[4]], dtype=float)
    return base_pace, deg_slopes, sigma


def estimate_train_params(
    raw_laps: pd.DataFrame,
    race_status: pd.DataFrame,
    train_max_year: int = TRAIN_MAX_YEAR,
) -> MDPParams:
    """Estima todos os parâmetros do MDP exclusivamente sobre Year <= train_max_year."""
    tr_raw = raw_laps[raw_laps["Year"] <= train_max_year].copy()
    tr_race = race_status[race_status["Year"] <= train_max_year].copy()

    # 1. Cadeia de Markov 3 estados (global + shrinkage por circuito)
    _, P_global = estimate_3state_markov(tr_race)

    # Prior Dirichlet proporcional a P_global (peso equivalente a ~300 voltas verdes / ~25 VSC / ~40 SC)
    prior_strength = np.array([300.0, 25.0, 40.0])[:, None] * P_global
    circuit_P: dict[str, np.ndarray] = {}
    for circ, sub_r in tr_race.groupby("Circuit"):
        c_circ, _ = estimate_3state_markov(sub_r)
        post = c_circ + prior_strength
        circuit_P[str(circ)] = post / post.sum(axis=1, keepdims=True)

    # 2. Perda líquida no pit stop (Verde / VSC / SC)
    pit_loss_global, circuit_pit_loss_green = estimate_pit_losses_3state(tr_raw, tr_race)
    vsc_ratio = float(pit_loss_global[1] / pit_loss_global[0])
    sc_ratio = float(pit_loss_global[2] / pit_loss_global[0])

    # 3. Voltas limpas secas em bandeira verde para modelo de pneu
    cg = tr_raw[
        (tr_raw["LapNumber"] > 1)
        & tr_raw["PitInTime_sec"].isna()
        & tr_raw["PitOutTime_sec"].isna()
        & (tr_raw["TrackStatusStr"] == "1")
        & tr_raw["IsAccurate"].astype(bool)
        & (~tr_raw["Deleted"].astype(bool))
        & tr_raw["Compound"].isin(COMPOUNDS)
        & (~tr_raw["Rainfall"])
        & tr_raw["LapTime_sec"].notna()
        & tr_raw["TyreLife"].notna()
        & tr_raw["Stint"].notna()
    ].copy()
    cg["FC"] = cg["LapTime_sec"] - FUEL_FILTER_APPROX * (cg["TotalLaps"] - cg["LapNumber"])
    stint_med = cg.groupby(["RaceId", "Driver", "Stint"])["FC"].transform("median")
    cg = cg[(cg["FC"] - stint_med).abs() <= 3.0].copy()

    base_pace, deg_global, sigma = fit_twoway_fe_tire_model(cg)

    # Quartil superior (p75) empírico da duração máxima de stint por composto (global e por circuito com shrinkage)
    stints = (
        tr_raw[
            tr_raw["Compound"].isin(COMPOUNDS)
            & (~tr_raw["Rainfall"])
            & tr_raw["TyreLife"].notna()
            & tr_raw["Stint"].notna()
        ]
        .groupby(["RaceId", "Driver", "Stint", "Compound", "Circuit"])["TyreLife"]
        .max()
        .reset_index()
    )
    cliff_age_global = np.array(
        [float(stints[stints["Compound"] == comp]["TyreLife"].quantile(0.75)) for comp in COMPOUNDS],
        dtype=float,
    )

    prior_stints = 15.0
    circuit_cliff_age: dict[str, np.ndarray] = {}
    for circ, sub_s in stints.groupby("Circuit"):
        c_cliff = cliff_age_global.copy()
        for ci, comp in enumerate(COMPOUNDS):
            sc = sub_s[sub_s["Compound"] == comp]["TyreLife"]
            if len(sc) >= 5:
                q75 = float(sc.quantile(0.75))
                n_s = float(len(sc))
                c_cliff[ci] = (n_s * q75 + prior_stints * cliff_age_global[ci]) / (n_s + prior_stints)
        circuit_cliff_age[str(circ)] = c_cliff

    # Degradação por circuito (Two-Way FE com shrinkage empírico para o global)
    circuit_deg: dict[str, np.ndarray] = {}
    prior_laps = 2000.0
    for circ, sub_c in cg.groupby("Circuit"):
        if len(sub_c) < 300:
            circuit_deg[str(circ)] = deg_global.copy()
            continue
        try:
            _, deg_c, _ = fit_twoway_fe_tire_model(sub_c, n_iter=10)
            w = len(sub_c) / (len(sub_c) + prior_laps)
            shrunk = w * deg_c + (1.0 - w) * deg_global
            # Piso físico mínimo para evitar degradação negativa em circuitos com baixa amostra
            circuit_deg[str(circ)] = np.maximum(shrunk, 0.015)
        except Exception:
            circuit_deg[str(circ)] = deg_global.copy()

    return MDPParams(
        P_global=P_global,
        pit_loss_global=pit_loss_global,
        vsc_discount_ratio=vsc_ratio,
        sc_discount_ratio=sc_ratio,
        base_pace=base_pace,
        deg_slope_global=deg_global,
        cliff_age_global=cliff_age_global,
        lap_noise_sigma=sigma,
        circuit_pit_loss_green=circuit_pit_loss_green,
        circuit_deg_slopes=circuit_deg,
        circuit_cliff_age=circuit_cliff_age,
        circuit_P=circuit_P,
    )


def get_circuit_spec(
    params: MDPParams, circuit: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (P_3x3, pit_loss_3, deg_slopes_3, cliff_age_3) para um circuito."""
    P = params.circuit_P.get(circuit, params.P_global)
    L_green = params.circuit_pit_loss_green.get(circuit, float(params.pit_loss_global[0]))
    pit_loss = np.array(
        [L_green, L_green * params.vsc_discount_ratio, L_green * params.sc_discount_ratio],
        dtype=float,
    )
    deg = params.circuit_deg_slopes.get(circuit, params.deg_slope_global)
    cliff = params.circuit_cliff_age.get(circuit, params.cliff_age_global)
    return P, pit_loss, deg, cliff


# ---------------------------------------------------------------------------
# 2. Solver do MDP por Indução Retroativa (Equação de Bellman)
# ---------------------------------------------------------------------------
def lap_tire_cost_table(
    base_pace: np.ndarray,
    deg_slopes: np.ndarray,
    cliff_age: np.ndarray,
    max_age: int,
) -> np.ndarray:
    """
    Tabela (3, max_age + 1) do custo de tempo de volta em bandeira verde para (composto, idade).
    Para idade > cliff_age[c], adiciona penalidade quadrática (efeito cliff do pneu).
    """
    ages = np.arange(max_age + 1, dtype=float)  # índice 1..max_age
    cost = np.zeros((3, max_age + 1), dtype=float)
    for c in range(3):
        over = np.maximum(0.0, ages - cliff_age[c])
        cost[c, :] = base_pace[c] + deg_slopes[c] * np.maximum(0.0, ages - 1.0) + CLIFF_QUAD_PENALTY * (over**2)
    return cost


def solve_pitstop_mdp(
    total_laps: int,
    P: np.ndarray,
    pit_loss: np.ndarray,
    base_pace: np.ndarray,
    deg_slopes: np.ndarray,
    cliff_age: np.ndarray,
    deterministic_green: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve o MDP de horizonte finito T por Indução Retroativa (Bellman).

    Estado: (t, c, a, s, u)
      - t in 0..T-1  (volta t+1 da corrida)
      - c in 0..2    (SOFT, MEDIUM, HARD)
      - a in 0..T    (idade do pneu em voltas; usamos 1..T)
      - s in 0..2    (Verde=0, VSC=1, SC=2)
      - u in 0..1    (0 = usou apenas 1 composto seco; 1 = cumpriu regra FIA >=2 compostos)

    Ações:
      - 0: STAY
      - 1: PIT -> SOFT
      - 2: PIT -> MEDIUM
      - 3: PIT -> HARD

    Se `deterministic_green=True`, resolve o MDP míope/determinístico assumindo que a pista
    permanecerá em Bandeira Verde (P_det = [[1,0,0], ...]) — usado como baseline para medir
    o Valor da Informação Estocástica (VSS).
    """
    T = int(total_laps)
    max_age = T + 1
    tire_cost = lap_tire_cost_table(base_pace, deg_slopes, cliff_age, max_age)

    if deterministic_green:
        P_eff = np.zeros((3, 3), dtype=float)
        P_eff[:, 0] = 1.0
        pit_loss_eff = np.full(3, pit_loss[0], dtype=float)
    else:
        P_eff = P
        pit_loss_eff = pit_loss

    # V_next[c, a, s, u]
    V_next = np.zeros((3, max_age + 1, 3, 2), dtype=float)
    V_next[:, :, :, 0] = FIA_DQ_PENALTY

    policy = np.zeros((T, 3, max_age + 1, 3, 2), dtype=np.int8)
    V_table = np.zeros((T, 3, max_age + 1, 3, 2), dtype=float)

    ages_idx = np.arange(1, T + 1)
    next_ages_stay = np.minimum(ages_idx + 1, max_age)

    for t in range(T - 1, -1, -1):
        # Valor esperado sobre o próximo regime s': EV[c, a, s, u] = sum_{s'} P[s, s'] * V_next[c, a, s', u]
        EV = np.einsum("ij,caju->caiu", P_eff, V_next)

        # Custo imediato do pneu na volta atual: só incide em Bandeira Verde (s=0);
        # em VSC/SC o pelotão é neutralizado ao mesmo delta.
        # shape: (3, T, 3, 1) para (c, a in 1..T, s, u)
        lap_cost = np.zeros((3, T, 3, 1), dtype=float)
        lap_cost[:, :, 0, 0] = tire_cost[:, ages_idx]

        # Ação 0: STAY -> (c, a+1, s', u)
        q_stay = lap_cost + EV[:, next_ages_stay, :, :]  # (3, T, 3, 2)

        if t == T - 1:
            # Última volta: não faz sentido parar nos boxes no fim da corrida
            best_val = q_stay
            best_act = np.zeros_like(q_stay, dtype=np.int8)
        else:
            q_all = np.empty((4, 3, T, 3, 2), dtype=float)
            q_all[0] = q_stay

            for new_c in range(3):
                # Ao parar no fim da volta t para new_c:
                # paga lap_cost + pit_loss[s], e próxima volta inicia em (new_c, age=1, s', u')
                # u' = 1 se u == 1 ou se new_c != c
                u_next_from_0 = np.array([1 if new_c != c else 0 for c in range(3)], dtype=int)
                ev_fresh = np.empty((3, 1, 3, 2), dtype=float)
                for c in range(3):
                    ev_fresh[c, 0, :, 0] = EV[new_c, 1, :, u_next_from_0[c]]
                    ev_fresh[c, 0, :, 1] = EV[new_c, 1, :, 1]

                q_all[new_c + 1] = lap_cost + pit_loss_eff[None, None, :, None] + ev_fresh

            best_act = np.argmin(q_all, axis=0).astype(np.int8)
            best_val = np.min(q_all, axis=0)

        V_table[t, :, 1 : T + 1, :, :] = best_val
        policy[t, :, 1 : T + 1, :, :] = best_act

        V_next = np.zeros_like(V_next)
        V_next[:, 1 : T + 1, :, :] = best_val

    return V_table, policy


# ---------------------------------------------------------------------------
# 3. Simulação de Estratégias & Backtest Out-of-Sample (2024-2025)
# ---------------------------------------------------------------------------
def evaluate_policy_on_regime_seq(
    regime_seq: np.ndarray,
    policy: np.ndarray,
    start_compound: int,
    pit_loss: np.ndarray,
    tire_cost: np.ndarray,
    is_deterministic_policy: bool = False,
) -> dict:
    """Executa uma política (MDP estocástico ou determinístico) numa sequência real de regimes."""
    T = len(regime_seq)
    c = int(start_compound)
    a = 1
    u = 0
    total_cost = 0.0
    n_pits = 0
    sc_vsc_pits = 0
    pit_laps: list[tuple[int, int, str]] = []

    for t in range(T):
        s_real = int(regime_seq[t])
        s_obs = 0 if is_deterministic_policy else s_real
        act = int(policy[t, c, a, s_obs, u])

        if s_real == 0:
            total_cost += float(tire_cost[c, a])

        if act > 0 and t < T - 1:
            new_c = act - 1
            total_cost += float(pit_loss[s_real])
            n_pits += 1
            if s_real > 0:
                sc_vsc_pits += 1
            pit_laps.append((t + 1, s_real, COMPOUNDS[new_c]))
            if new_c != c:
                u = 1
            c = new_c
            a = 1
        else:
            a = min(a + 1, T)

    if u == 0:
        total_cost += FIA_DQ_PENALTY

    return {
        "cost": total_cost,
        "n_pits": n_pits,
        "sc_vsc_pits": sc_vsc_pits,
        "pit_laps": pit_laps,
    }


def evaluate_fixed_heuristic(
    regime_seq: np.ndarray,
    start_compound: int,
    pit_schedule: list[tuple[int, int]],  # [(lap_1based, new_comp_idx), ...]
    pit_loss: np.ndarray,
    tire_cost: np.ndarray,
) -> dict:
    """Avalia uma estratégia determinística fixa (1 parada ou 2 paradas) na mesma corrida."""
    T = len(regime_seq)
    sched = dict(pit_schedule)
    c = int(start_compound)
    a = 1
    u = 0
    total_cost = 0.0
    n_pits = 0
    sc_vsc_pits = 0

    for t in range(T):
        lap = t + 1
        s_real = int(regime_seq[t])
        if s_real == 0:
            total_cost += float(tire_cost[c, a])
        if lap in sched and t < T - 1:
            new_c = sched[lap]
            total_cost += float(pit_loss[s_real])
            n_pits += 1
            if s_real > 0:
                sc_vsc_pits += 1
            if new_c != c:
                u = 1
            c = new_c
            a = 1
        else:
            a = min(a + 1, T)

    if u == 0:
        total_cost += FIA_DQ_PENALTY
    return {"cost": total_cost, "n_pits": n_pits, "sc_vsc_pits": sc_vsc_pits}


def evaluate_real_driver_strategy(
    drv_laps: pd.DataFrame,
    regime_seq: np.ndarray,
    pit_loss: np.ndarray,
    tire_cost: np.ndarray,
) -> dict | None:
    """
    Avalia a estratégia real executada por um piloto no mesmo modelo de custo
    (mesma função de degradação e mesma perda de pit sob o regime real s_t),
    permitindo comparação contrafactual justa sem viés de velocidade de carro.
    """
    T = len(regime_seq)
    drv_laps = drv_laps.sort_values("LapNumber")
    if len(drv_laps) < int(0.95 * T):
        return None
    if not drv_laps["Compound"].isin(COMPOUNDS).all():
        return None

    # Constrói sequência de compostos e paradas volta a volta
    by_lap = drv_laps.set_index("LapNumber")
    used_compounds: set[str] = set()
    total_cost = 0.0
    n_pits = 0
    sc_vsc_pits = 0
    start_comp = str(drv_laps["Compound"].iloc[0])

    a = 1
    prev_comp = start_comp
    for t in range(T):
        lap = t + 1
        s_real = int(regime_seq[t])
        if lap in by_lap.index:
            row = by_lap.loc[lap]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            comp = str(row["Compound"])
            used_compounds.add(comp)
            c_idx = COMP_IDX[comp]
            is_pit = pd.notna(row["PitInTime_sec"]) and (t < T - 1)
            if s_real == 0:
                total_cost += float(tire_cost[c_idx, min(a, tire_cost.shape[1] - 1)])
            if is_pit:
                total_cost += float(pit_loss[s_real])
                n_pits += 1
                if s_real > 0:
                    sc_vsc_pits += 1
                a = 1
            else:
                a = min(a + 1, T)
            prev_comp = comp
        else:
            c_idx = COMP_IDX[prev_comp]
            if s_real == 0:
                total_cost += float(tire_cost[c_idx, min(a, tire_cost.shape[1] - 1)])
            a = min(a + 1, T)

    if len(used_compounds) < 2:
        return None  # Exclui casos anômalos / desclassificações

    return {
        "start_comp": COMP_IDX[start_comp],
        "cost": total_cost,
        "n_pits": n_pits,
        "sc_vsc_pits": sc_vsc_pits,
    }


def run_out_of_sample_backtest(
    raw_laps: pd.DataFrame,
    race_status: pd.DataFrame,
    races_meta: pd.DataFrame,
    params: MDPParams,
) -> tuple[pd.DataFrame, dict]:
    """
    Avalia as políticas treinadas em 2018-2023 em todas as corridas secas e sem
    bandeira vermelha de 2024-2025.
    """
    test_races = races_meta[
        (races_meta["Year"] >= TEST_MIN_YEAR)
        & (races_meta["IsDryRace"])
        & (~races_meta["HasRedFlag"])
        & (~races_meta["IsShortOrAbortedRace"])
    ].sort_values(["Year", "StartDate", "RaceId"])

    race_rows: list[dict] = []
    case_study: dict | None = None
    best_vss = -1.0

    for _, rmeta in test_races.iterrows():
        rid = str(rmeta["RaceId"])
        circ = str(rmeta["Circuit"])
        rs_race = race_status[race_status["RaceId"] == rid].sort_values("LapNumber")
        if rs_race.empty:
            continue

        regime_seq = rs_race["Regime3_Leader"].to_numpy(dtype=int)
        T = len(regime_seq)
        has_sc_vsc = bool((regime_seq > 0).any())

        P_c, pit_loss_c, deg_c, cliff_c = get_circuit_spec(params, circ)
        tire_cost = lap_tire_cost_table(params.base_pace, deg_c, cliff_c, T + 1)

        # Resolve MDP estocástico (3 regimes) e MDP determinístico (ignora SC/VSC)
        _, pol_stoch = solve_pitstop_mdp(
            T, P_c, pit_loss_c, params.base_pace, deg_c, cliff_c, deterministic_green=False
        )
        _, pol_det = solve_pitstop_mdp(
            T, P_c, pit_loss_c, params.base_pace, deg_c, cliff_c, deterministic_green=True
        )

        # Avalia sobre os pilotos que completaram a corrida (usando o mesmo composto inicial de cada piloto!)
        rl_race = raw_laps[raw_laps["RaceId"] == rid]
        real_evals = []
        stoch_costs, det_costs, fix1_costs, fix2_costs = [], [], [], []
        stoch_pits, det_pits, real_pits = [], [], []
        stoch_sc_pits, real_sc_pits = [], []

        for _, grp in rl_race.groupby("Driver"):
            ev_real = evaluate_real_driver_strategy(grp, regime_seq, pit_loss_c, tire_cost)
            if ev_real is None:
                continue
            sc0 = ev_real["start_comp"]
            alt1 = COMP_IDX["HARD"] if sc0 != COMP_IDX["HARD"] else COMP_IDX["MEDIUM"]
            alt2 = COMP_IDX["MEDIUM"] if alt1 == COMP_IDX["HARD"] else COMP_IDX["HARD"]

            ev_s = evaluate_policy_on_regime_seq(regime_seq, pol_stoch, sc0, pit_loss_c, tire_cost, False)
            ev_d = evaluate_policy_on_regime_seq(regime_seq, pol_det, sc0, pit_loss_c, tire_cost, True)
            ev_1 = evaluate_fixed_heuristic(regime_seq, sc0, [(int(0.45 * T), alt1)], pit_loss_c, tire_cost)
            ev_2 = evaluate_fixed_heuristic(
                regime_seq, sc0, [(int(0.33 * T), alt1), (int(0.67 * T), alt2)], pit_loss_c, tire_cost
            )

            real_evals.append(ev_real)
            stoch_costs.append(ev_s["cost"])
            det_costs.append(ev_d["cost"])
            fix1_costs.append(ev_1["cost"])
            fix2_costs.append(ev_2["cost"])
            stoch_pits.append(ev_s["n_pits"])
            det_pits.append(ev_d["n_pits"])
            real_pits.append(ev_real["n_pits"])
            stoch_sc_pits.append(ev_s["sc_vsc_pits"])
            real_sc_pits.append(ev_real["sc_vsc_pits"])

        if not real_evals:
            continue

        mean_real = float(np.mean([e["cost"] for e in real_evals]))
        mean_stoch = float(np.mean(stoch_costs))
        mean_det = float(np.mean(det_costs))
        mean_fix1 = float(np.mean(fix1_costs))
        mean_fix2 = float(np.mean(fix2_costs))
        vss = mean_det - mean_stoch  # Ganho da política adaptativa sobre a determinística

        race_rows.append(
            {
                "RaceId": rid,
                "Year": int(rmeta["Year"]),
                "Circuit": circ,
                "TotalLaps": T,
                "Has_SC_VSC": has_sc_vsc,
                "SC_VSC_Laps": int((regime_seq > 0).sum()),
                "N_Finishers": len(real_evals),
                "Cost_MDP_Stoch": mean_stoch,
                "Cost_MDP_Det": mean_det,
                "Cost_Fix1": mean_fix1,
                "Cost_Fix2": mean_fix2,
                "Cost_Real": mean_real,
                "Gain_vs_Det_s": vss,
                "Gain_vs_Real_s": mean_real - mean_stoch,
                "Gain_vs_Fix1_s": mean_fix1 - mean_stoch,
                "Gain_vs_Fix2_s": mean_fix2 - mean_stoch,
                "Pits_MDP_Stoch": float(np.mean(stoch_pits)),
                "Pits_MDP_Det": float(np.mean(det_pits)),
                "Pits_Real": float(np.mean(real_pits)),
                "SC_Pits_MDP": float(np.mean(stoch_sc_pits)),
                "SC_Pits_Real": float(np.mean(real_sc_pits)),
            }
        )

        # Seleciona estudo de caso ilustrativo com SC/VSC e ganho expressivo do MDP adaptativo
        if has_sc_vsc and vss > best_vss and int((regime_seq > 0).sum()) >= 3:
            best_vss = vss
            ev_s_m = evaluate_policy_on_regime_seq(
                regime_seq, pol_stoch, COMP_IDX["MEDIUM"], pit_loss_c, tire_cost, False
            )
            ev_d_m = evaluate_policy_on_regime_seq(
                regime_seq, pol_det, COMP_IDX["MEDIUM"], pit_loss_c, tire_cost, True
            )
            # Distribuição das voltas de pit reais nesta corrida
            real_pit_laps = rl_race[rl_race["PitInTime_sec"].notna()]["LapNumber"].to_numpy(dtype=int)
            case_study = {
                "RaceId": rid,
                "Year": int(rmeta["Year"]),
                "Circuit": circ,
                "TotalLaps": T,
                "regime_seq": regime_seq,
                "mdp_stoch": ev_s_m,
                "mdp_det": ev_d_m,
                "real_pit_laps": real_pit_laps,
            }

    return pd.DataFrame(race_rows), (case_study or {})


def simulate_monte_carlo_mdp(
    params: MDPParams,
    circuit: str,
    total_laps: int,
    n_sim: int = 1000,
    seed: int = 42,
) -> dict:
    """Simula n_sim corridas via Cadeia de Markov 3 estados comparando MDP Estocástico vs. Determinístico."""
    rng = np.random.default_rng(seed)
    P_c, pit_loss_c, deg_c, cliff_c = get_circuit_spec(params, circuit)
    tire_cost = lap_tire_cost_table(params.base_pace, deg_c, cliff_c, total_laps + 1)

    _, pol_stoch = solve_pitstop_mdp(
        total_laps, P_c, pit_loss_c, params.base_pace, deg_c, cliff_c, False
    )
    _, pol_det = solve_pitstop_mdp(
        total_laps, P_c, pit_loss_c, params.base_pace, deg_c, cliff_c, True
    )

    costs_s = np.zeros(n_sim)
    costs_d = np.zeros(n_sim)
    costs_f1 = np.zeros(n_sim)
    pits_s = np.zeros(n_sim, dtype=int)
    has_sc = np.zeros(n_sim, dtype=bool)

    for k in range(n_sim):
        seq = np.zeros(total_laps, dtype=int)
        s = 0
        for t in range(total_laps):
            seq[t] = s
            s = int(rng.choice(3, p=P_c[s]))
        has_sc[k] = bool((seq > 0).any())

        ev_s = evaluate_policy_on_regime_seq(seq, pol_stoch, COMP_IDX["MEDIUM"], pit_loss_c, tire_cost, False)
        ev_d = evaluate_policy_on_regime_seq(seq, pol_det, COMP_IDX["MEDIUM"], pit_loss_c, tire_cost, True)
        ev_1 = evaluate_fixed_heuristic(
            seq, COMP_IDX["MEDIUM"], [(int(0.45 * total_laps), COMP_IDX["HARD"])], pit_loss_c, tire_cost
        )
        costs_s[k] = ev_s["cost"]
        costs_d[k] = ev_d["cost"]
        costs_f1[k] = ev_1["cost"]
        pits_s[k] = ev_s["n_pits"]

    return {
        "circuit": circuit,
        "costs_stoch": costs_s,
        "costs_det": costs_d,
        "costs_fix1": costs_f1,
        "pits_stoch": pits_s,
        "has_sc": has_sc,
    }


# ---------------------------------------------------------------------------
# 4. Visualizações
# ---------------------------------------------------------------------------
def plot_policy_heatmaps(params: MDPParams) -> None:
    """
    Salva graficos/mdp_politica_otima.png:
    Mapas de decisão (Volta t x Idade do pneu a) para quem largou de MEDIUM (u=0),
    comparando Bandeira Verde vs. VSC vs. Safety Car Físico em Sakhir (alta deg.) e Monza (baixa deg.).
    """
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    circuits = [("Sakhir", 57), ("Monza", 53)]
    cmap = ListedColormap(["#e9eef5", "#e63946", "#f4a261", "#2a9d8f"])  # STAY, SOFT, MED, HARD

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), sharex=False, sharey=False)
    for row_idx, (circ, T) in enumerate(circuits):
        P_c, pit_loss_c, deg_c, cliff_c = get_circuit_spec(params, circ)
        _, pol = solve_pitstop_mdp(
            T, P_c, pit_loss_c, params.base_pace, deg_c, cliff_c, False
        )
        # Fatia: composto atual = MEDIUM (1), ainda não cumpriu regra FIA (u = 0)
        max_a_show = min(40, T)
        for s_idx, reg_name in enumerate(REGIMES):
            ax = axes[row_idx, s_idx]
            # grid[age-1, lap-1] = ação ótima
            grid = pol[:, COMP_IDX["MEDIUM"], 1 : max_a_show + 1, s_idx, 0].T.astype(float)
            # Mascara combinações impossíveis (idade > volta atual)
            for a_i in range(max_a_show):
                for t_i in range(T):
                    if (a_i + 1) > (t_i + 1):
                        grid[a_i, t_i] = np.nan

            cmap_masked = cmap.copy()
            cmap_masked.set_bad(color="#f8f9fa")
            ax.imshow(
                grid,
                origin="lower",
                aspect="auto",
                cmap=cmap_masked,
                vmin=0,
                vmax=3,
                extent=[1, T, 1, max_a_show],
                interpolation="nearest",
            )
            ax.set_title(
                f"{circ} ({T}v) — {reg_name}\n(Pit loss: {pit_loss_c[s_idx]:.1f}s)",
                fontsize=10.5,
            )
            if row_idx == 1:
                ax.set_xlabel("Volta da Corrida (t)")
            if s_idx == 0:
                ax.set_ylabel("Idade do Pneu MEDIUM (voltas)")
            ax.grid(alpha=0.2, linestyle=":")

    legend_handles = [
        Patch(facecolor="#e9eef5", edgecolor="gray", label="Permanecer na pista (STAY)"),
        Patch(facecolor="#e63946", edgecolor="gray", label="Pit -> SOFT"),
        Patch(facecolor="#f4a261", edgecolor="gray", label="Pit -> MEDIUM"),
        Patch(facecolor="#2a9d8f", edgecolor="gray", label="Pit -> HARD"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Política Ótima do MDP (Stint Inicial de MEDIUM, Regra FIA u=0) — Verde vs. VSC vs. Safety Car",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(GRAFICOS_DIR / "mdp_politica_otima.png", dpi=150)
    plt.close(fig)


def plot_backtest_results(bt_df: pd.DataFrame) -> None:
    """
    Salva graficos/mdp_backtest_2024_2025.png:
    Painel esquerdo: ganho médio de tempo do MDP Estocástico vs. baselines (Real, Fixa 1P, Fixa 2P).
    Painel direito: distribuição por corrida do ganho do MDP vs. Heurística Fixa 1 Parada (2024-2025).
    """
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Painel 1: Ganho médio (segundos) do MDP Estocástico vs. baselines
    sc_df = bt_df[bt_df["Has_SC_VSC"]]
    gr_df = bt_df[~bt_df["Has_SC_VSC"]]

    labels = ["vs. Estratégia\nReal (2024-25)", "vs. Fixa\n1 Parada", "vs. Fixa\n2 Paradas"]
    all_vals = [bt_df["Gain_vs_Real_s"].mean(), bt_df["Gain_vs_Fix1_s"].mean(), bt_df["Gain_vs_Fix2_s"].mean()]
    sc_vals = [sc_df["Gain_vs_Real_s"].mean(), sc_df["Gain_vs_Fix1_s"].mean(), sc_df["Gain_vs_Fix2_s"].mean()]
    gr_vals = [gr_df["Gain_vs_Real_s"].mean(), gr_df["Gain_vs_Fix1_s"].mean(), gr_df["Gain_vs_Fix2_s"].mean()]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, all_vals, width=w, label=f"Todas ({len(bt_df)} corridas)", color="#4c72b0")
    b2 = ax1.bar(x, sc_vals, width=w, label=f"Com SC/VSC ({len(sc_df)} corridas)", color="#dd8452")
    b3 = ax1.bar(x + w, gr_vals, width=w, label=f"100% Verde ({len(gr_df)} corridas)", color="#55a868")

    ax1.axhline(0, color="black", lw=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Tempo Médio Economizado pelo MDP (s)")
    ax1.set_title("Validação Out-of-Sample (2024–2025)\nGanho Médio do MDP Estocástico")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            offset = 0.35 if h >= 0 else -0.45
            va = "bottom" if h >= 0 else "top"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + offset,
                f"{h:+.1f}s",
                ha="center",
                va=va,
                fontsize=8,
                fontweight="bold",
            )
    ymin = min(min(all_vals), min(sc_vals), min(gr_vals), 0) - 2.0
    ymax = max(max(all_vals), max(sc_vals), max(gr_vals)) + 3.5
    ax1.set_ylim(ymin, ymax)

    # Painel 2: Top 12 corridas 2024-2025 por ganho do MDP vs. Heurística Fixa 1 Parada
    top12 = bt_df.sort_values("Gain_vs_Fix1_s", ascending=True).tail(12)
    race_labels = [
        f"{r.Circuit} {r.Year}" + (f" ({r.SC_VSC_Laps}v SC/VSC)" if r.Has_SC_VSC else " (Verde)")
        for r in top12.itertuples()
    ]
    bar_colors = ["#dd8452" if r.Has_SC_VSC else "#55a868" for r in top12.itertuples()]
    y_pos = np.arange(len(top12))
    bars2 = ax2.barh(y_pos, top12["Gain_vs_Fix1_s"], color=bar_colors, alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(race_labels, fontsize=8.5)
    ax2.set_xlabel("Tempo Economizado: MDP Estocástico vs. Fixa 1 Parada (s)")
    ax2.set_title("Top 12 Corridas 2024–2025 por Economia do MDP\n(Laranja = com SC/VSC | Verde = 100% Bandeira Verde)")
    ax2.grid(axis="x", alpha=0.25)
    for bar in bars2:
        val = bar.get_width()
        ax2.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"+{val:.1f}s", va="center", fontsize=8)
    ax2.set_xlim(0, max(top12["Gain_vs_Fix1_s"].max() * 1.18, 5.0))

    fig.suptitle(
        "Backtest Out-of-Sample (Treino 2018–2023 → Teste 2024–2025, 38 Corridas Secas)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(GRAFICOS_DIR / "mdp_backtest_2024_2025.png", dpi=150)
    plt.close(fig)


def plot_case_study_and_mc(case_study: dict, mc_res: dict) -> None:
    """
    Salva graficos/mdp_estudo_caso_e_mc.png:
    Painel esquerdo: Estudo de caso real de 2024-2025 (timeline de SC/VSC + pits reais vs. MDP).
    Painel direito: Distribuição Monte Carlo (1.000 corridas) da economia do MDP Estocástico vs. Determinístico.
    """
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    if case_study:
        T = case_study["TotalLaps"]
        seq = case_study["regime_seq"]
        laps = np.arange(1, T + 1)

        # Histograma de paradas reais por volta
        bins = np.arange(0.5, T + 1.5, 1.0)
        ax1.hist(
            case_study["real_pit_laps"],
            bins=bins,
            color="#4c72b0",
            alpha=0.55,
            label="Pit stops reais (grid)",
        )
        # Sombreia janelas de VSC e SC
        vsc_labeled, sc_labeled = False, False
        for t, s in enumerate(seq):
            if s == 1:
                ax1.axvspan(t + 0.5, t + 1.5, color="#f4a261", alpha=0.35, label="VSC" if not vsc_labeled else None)
                vsc_labeled = True
            elif s == 2:
                ax1.axvspan(t + 0.5, t + 1.5, color="#e63946", alpha=0.25, label="Safety Car" if not sc_labeled else None)
                sc_labeled = True

        # Marca paradas do MDP Estocástico vs Determinístico
        for idx, (lap_p, _, comp_p) in enumerate(case_study["mdp_stoch"]["pit_laps"]):
            ax1.axvline(
                lap_p,
                color="#2a9d8f",
                lw=2.5,
                linestyle="-",
                label=f"MDP Estocástico (v.{lap_p}->{comp_p[0]})" if idx == 0 else f"MDP Estoc. (v.{lap_p}->{comp_p[0]})",
            )
        for idx, (lap_p, _, comp_p) in enumerate(case_study["mdp_det"]["pit_laps"]):
            ax1.axvline(
                lap_p,
                color="#264653",
                lw=2.0,
                linestyle="--",
                label=f"MDP Determinístico (v.{lap_p}->{comp_p[0]})" if idx == 0 else f"MDP Determ. (v.{lap_p}->{comp_p[0]})",
            )

        vss_case = case_study["mdp_det"]["cost"] - case_study["mdp_stoch"]["cost"]
        ax1.set_xlabel("Volta da Corrida")
        ax1.set_ylabel("Número de Pilotos nos Boxes")
        ax1.set_title(
            f"Estudo de Caso: {case_study['Circuit']} {case_study['Year']}\n"
            f"(Ganho do MDP Adaptativo vs. Determinístico: +{vss_case:.2f}s)"
        )
        ax1.set_xlim(1, T)
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(fontsize=8, loc="upper right")

    # Painel 2: Monte Carlo — Distribuição de economia nas corridas em que houve adaptação sob SC/VSC (|delta| > 0.5s)
    vss_mc = mc_res["costs_det"] - mc_res["costs_stoch"]
    adapted = vss_mc[np.abs(vss_mc) > 0.5]
    ax2.hist(adapted, bins=20, color="#2a9d8f", alpha=0.85, edgecolor="white")
    ax2.axvline(0.0, color="black", lw=1.2)
    ax2.axvline(adapted.mean(), color="#e63946", lw=2, linestyle="--", label=f"Média (adaptadas): {adapted.mean():+.2f}s")
    ax2.axvline(np.median(adapted), color="#264653", lw=2, linestyle=":", label=f"Mediana: {np.median(adapted):+.2f}s")
    ax2.set_xlabel("Economia de Tempo: MDP Estocástico vs. Determinístico (s)")
    ax2.set_ylabel("Frequência (Simulações)")
    ax2.set_title(
        f"Monte Carlo ({len(vss_mc)} corridas em {mc_res['circuit']})\n"
        f"{len(adapted)} Simulações com Adaptação a SC/VSC (Média geral: {vss_mc.mean():+.2f}s)"
    )
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    fig.suptitle(
        "Comportamento Dinâmico do MDP: Estudo de Caso Real & Validação Monte Carlo",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(GRAFICOS_DIR / "mdp_estudo_caso_e_mc.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Execução Principal e Relatório no Terminal
# ---------------------------------------------------------------------------
def main() -> None:
    raw_laps, race_status, races_meta = load_datasets()
    params = estimate_train_params(raw_laps, race_status, train_max_year=TRAIN_MAX_YEAR)

    print("=" * 84)
    print(f"1. PARÂMETROS DO MDP ESTIMADOS NO TREINO (2018-{TRAIN_MAX_YEAR})")
    print("=" * 84)
    print("\n[A] Matriz de Transição 3 Estados (Verde / VSC / SC Físico):")
    print(pd.DataFrame(params.P_global, index=REGIMES, columns=REGIMES).round(4).to_string())

    pi3 = np.linalg.matrix_power(params.P_global, 500)[0]
    dur_vsc = 1.0 / (1.0 - params.P_global[1, 1])
    dur_sc = 1.0 / (1.0 - params.P_global[2, 2])
    print(
        f"    Estacionária: Verde={pi3[0]:.4f}, VSC={pi3[1]:.4f}, SC={pi3[2]:.4f} | "
        f"Duração esperada: VSC={dur_vsc:.2f}v, SC={dur_sc:.2f}v"
    )

    print("\n[B] Perda Líquida de Pit Stop Global (vs. carros na pista nas mesmas voltas):")
    for reg, loss in zip(REGIMES, params.pit_loss_global):
        print(f"    {reg:10s}: {loss:.2f}s")
    print(
        f"    Desconto relativo: VSC = {(1 - params.vsc_discount_ratio) * 100:.1f}%, "
        f"SC Físico = {(1 - params.sc_discount_ratio) * 100:.1f}%"
    )

    print("\n[C] Modelo de Pneu (Two-Way FE: Corrida-Piloto + Corrida-Volta, ref = MEDIUM idade 1):")
    tire_tbl = pd.DataFrame(
        {
            "Composto": COMPOUNDS,
            "Ritmo_Base_Idade1_s": params.base_pace,
            "Degradacao_s_por_volta": params.deg_slope_global,
            "Cliff_p75_stint_voltas": params.cliff_age_global,
        }
    )
    print(tire_tbl.round(4).to_string(index=False))
    print(f"    Ruído residual volta a volta (sigma): {params.lap_noise_sigma:.4f}s")

    # Comparação ilustrativa Sakhir vs Monza
    print("\n" + "=" * 84)
    print("2. EXEMPLO DE SOLUÇÃO DO MDP (SAKHIR vs. MONZA, LARGANDO DE MEDIUM)")
    print("=" * 84)
    for circ, T in [("Sakhir", 57), ("Monza", 53)]:
        P_c, pit_loss_c, deg_c, cliff_c = get_circuit_spec(params, circ)
        V_s, pol_s = solve_pitstop_mdp(T, P_c, pit_loss_c, params.base_pace, deg_c, cliff_c, False)
        V_d, _ = solve_pitstop_mdp(T, P_c, pit_loss_c, params.base_pace, deg_c, cliff_c, True)
        # Simula cenário 100% verde sob política ótima
        green_seq = np.zeros(T, dtype=int)
        tc = lap_tire_cost_table(params.base_pace, deg_c, cliff_c, T + 1)
        ev_g = evaluate_policy_on_regime_seq(green_seq, pol_s, COMP_IDX["MEDIUM"], pit_loss_c, tc, False)
        pits_desc = ", ".join(f"v.{lp}->{cp}" for lp, _, cp in ev_g["pit_laps"])
        print(
            f"  {circ:7s} ({T}v) | Pit Verde={pit_loss_c[0]:.1f}s, SC={pit_loss_c[2]:.1f}s | "
            f"Deg M={deg_c[1]:.4f}s/v | Valor Esperado V_1(M)={V_s[0, 1, 1, 0, 0]:.2f}s "
            f"(Det={V_d[0, 1, 1, 0, 0]:.2f}s) | Em 100% Verde: {ev_g['n_pits']} pit(s) [{pits_desc}]"
        )

    # Backtest Out-of-Sample 2024-2025
    bt_df, case_study = run_out_of_sample_backtest(raw_laps, race_status, races_meta, params)
    sc_df = bt_df[bt_df["Has_SC_VSC"]]
    gr_df = bt_df[~bt_df["Has_SC_VSC"]]

    print("\n" + "=" * 84)
    print(f"3. BACKTEST OUT-OF-SAMPLE ({TEST_MIN_YEAR}-2025): {len(bt_df)} CORRIDAS SECAS SEM BANDEIRA VERMELHA")
    print("=" * 84)
    summary_rows = []
    for label, sub in [
        (f"Todas ({len(bt_df)} corridas)", bt_df),
        (f"Com SC/VSC ({len(sc_df)} corridas)", sc_df),
        (f"100% Verde ({len(gr_df)} corridas)", gr_df),
    ]:
        summary_rows.append(
            {
                "Subconjunto": label,
                "Ganho_vs_Real_s": sub["Gain_vs_Real_s"].mean(),
                "Ganho_vs_Fix1_s": sub["Gain_vs_Fix1_s"].mean(),
                "Ganho_vs_Fix2_s": sub["Gain_vs_Fix2_s"].mean(),
                "Ganho_vs_Det_s (VSS)": sub["Gain_vs_Det_s"].mean(),
                "Pits_MDP": sub["Pits_MDP_Stoch"].mean(),
                "Pits_Real": sub["Pits_Real"].mean(),
                "Pits_em_SC_MDP": sub["SC_Pits_MDP"].mean(),
                "Pits_em_SC_Real": sub["SC_Pits_Real"].mean(),
            }
        )
    print(pd.DataFrame(summary_rows).round(2).to_string(index=False))

    print("\nTop 8 Corridas de 2024-2025 com Maior Ganho da Política Adaptativa (MDP Estocástico vs. Determinístico):")
    top8 = sc_df.sort_values("Gain_vs_Det_s", ascending=False).head(8)[
        ["Year", "Circuit", "SC_VSC_Laps", "Gain_vs_Det_s", "Gain_vs_Real_s", "Pits_MDP_Stoch", "Pits_Real"]
    ]
    print(top8.round(2).to_string(index=False))

    # Validação Monte Carlo (Sakhir, 1000 corridas)
    mc_res = simulate_monte_carlo_mdp(params, "Sakhir", 57, n_sim=1000, seed=42)
    vss_mc = mc_res["costs_det"] - mc_res["costs_stoch"]
    print("\n" + "=" * 84)
    print("4. SIMULAÇÃO MONTE CARLO (1.000 CORRIDAS EM SAKHIR)")
    print("=" * 84)
    print(f"  Economia média geral (MDP Estocástico vs. Determinístico): +{vss_mc.mean():.2f}s")
    print(
        f"  Economia nas {int(mc_res['has_sc'].sum())} corridas com SC/VSC: "
        f"+{vss_mc[mc_res['has_sc']].mean():.2f}s (mediana +{np.median(vss_mc[mc_res['has_sc']]):.2f}s)"
    )
    print(f"  Média de pit stops do MDP Estocástico: {mc_res['pits_stoch'].mean():.2f}")

    # Salva tabela de backtest e gera os 3 gráficos
    bt_out = DATA_DIR / "mdp_backtest_2024_2025.csv"
    bt_df.to_csv(bt_out, index=False)
    plot_policy_heatmaps(params)
    plot_backtest_results(bt_df)
    plot_case_study_and_mc(case_study, mc_res)
    print(
        f"\nResultados salvos em:\n"
        f"  - {bt_out}\n"
        f"  - {GRAFICOS_DIR / 'mdp_politica_otima.png'}\n"
        f"  - {GRAFICOS_DIR / 'mdp_backtest_2024_2025.png'}\n"
        f"  - {GRAFICOS_DIR / 'mdp_estudo_caso_e_mc.png'}"
    )


if __name__ == "__main__":
    main()

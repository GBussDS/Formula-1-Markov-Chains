"""
Análises Teóricas e Estatísticas para Cadeias de Markov na Fórmula 1 (Upgrades 1–3).

1. Teorema de Agregabilidade Forte de Kemeny-Snell (1976) + Teste Qui-Quadrado de
   permanência geométrica na partição de 4 blocos {Novo: 1..8, Medio: 9..16,
   Desgastado: 17..24, Critico: 25+}.
2. Análise Espectral de Cadeias Não-Reversíveis (autovalores complexos de P^T,
   gap espectral, tempo de relaxação e período de oscilação vs. E[stint]),
   gerando graficos/espectro_autovalores.png.
3. Validação Estatística da Cadeia de Safety Car / VSC (2 estados) nas 173 corridas
   (2018-2025): Anderson-Goodman Ordem 0 vs. 1, Ordem 1 vs. 2, Homogeneidade
   Voltas 1-3 vs. Restante da Corrida, e Qui-Quadrado / dispersão de duração vs. Geométrica.

Uso:
    python src/analise_teorica.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import markov_pitstop as mp  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
GRAFICOS_DIR = PROJECT_ROOT / "graficos"

BLOCOS_4 = [
    ("Novo (1-8)", 1, 8),
    ("Medio (9-16)", 9, 16),
    ("Desgastado (17-24)", 17, 24),
    ("Critico (25+)", 25, 999),
]


# ---------------------------------------------------------------------------
# Upgrade 1: Kemeny-Snell Strong Lumpability & Geometric Sojourn Test
# ---------------------------------------------------------------------------
def verificar_kemeny_snell(P: np.ndarray, A_max: int) -> pd.DataFrame:
    """
    Avalia a condição necessária e suficiente de Kemeny & Snell (1976):
    para uma partição B = {B_1, ..., B_m}, a cadeia agregada preserva a propriedade
    de Markov para qualquer distribuição inicial se e somente se P(a, B_J) é
    constante para todo micro-estado a dentro de cada bloco B_I.
    Retorna a discrepância max - min de P(a, B_J) dentro de cada bloco B_I.
    """
    rows: list[dict] = []
    block_ages = {
        name: [a for a in range(1, A_max + 1) if lo <= a <= hi]
        for name, lo, hi in BLOCOS_4
    }

    for b_name, ages in block_ages.items():
        if not ages:
            rows.append(
                {
                    "Bloco_Origem": b_name,
                    "Idades_Ativas": "vazio",
                    "N_Estados": 0,
                    "Disc_para_Novo": np.nan,
                    "Disc_para_Medio": np.nan,
                    "Disc_para_Desgastado": np.nan,
                    "Disc_para_Critico": np.nan,
                    "Disc_Maxima": np.nan,
                }
            )
            continue

        mat = np.zeros((len(ages), len(BLOCOS_4)), dtype=float)
        for idx_a, a in enumerate(ages):
            for idx_j, (j_name, _, _) in enumerate(BLOCOS_4):
                dest_idxs = [d - 1 for d in block_ages[j_name]]
                mat[idx_a, idx_j] = float(P[a - 1, dest_idxs].sum()) if dest_idxs else 0.0

        disc = mat.max(axis=0) - mat.min(axis=0)
        rows.append(
            {
                "Bloco_Origem": b_name,
                "Idades_Ativas": f"{ages[0]}..{ages[-1]}",
                "N_Estados": len(ages),
                "Disc_para_Novo": disc[0],
                "Disc_para_Medio": disc[1],
                "Disc_para_Desgastado": disc[2],
                "Disc_para_Critico": disc[3],
                "Disc_Maxima": float(disc.max()),
            }
        )

    return pd.DataFrame(rows)


def testar_permanencia_geometrica_bloco(df: pd.DataFrame) -> dict:
    """
    Testa via Qui-Quadrado de Pearson se o tempo de permanência observado no bloco
    Novo (idades 1..8) segue a distribuição Geométrica imposta por um modelo de 4 estados.
    """
    valid = df[
        (df["NextLap"] == df["LapNumber"] + 1)
        & (df["LapNumber"] <= df["TotalLaps"] - mp.JANELA_FIM_CORRIDA)
    ].copy()

    sojourns: list[int] = []
    for _, g in valid.groupby(["RaceId", "Driver", "Stint"]):
        g = g.sort_values("StintLap")
        if int(g["StintLap"].iloc[0]) != 1:
            continue
        sub8 = g[g["StintLap"] <= 8]
        pits8 = sub8[sub8["TyrePit"]]
        if not pits8.empty:
            sojourns.append(int(pits8["StintLap"].iloc[0]))
        elif len(sub8) == 8:
            # Ficou as 8 voltas completas e transitou para Medio na volta 9
            sojourns.append(8)

    soj = np.asarray(sojourns, dtype=int)
    p_hat = 1.0 / float(soj.mean())

    # Agrupamento em 3 faixas para garantir frequências esperadas >= 5: [1-4], [5-7], [>=8]
    obs_raw = [int((soj == k).sum()) for k in range(1, 8)] + [int((soj >= 8).sum())]
    exp_raw = (
        np.array([p_hat * ((1.0 - p_hat) ** (k - 1)) for k in range(1, 8)] + [(1.0 - p_hat) ** 7])
        * len(soj)
    )
    obs_grp = [sum(obs_raw[:4]), sum(obs_raw[4:7]), obs_raw[7]]
    exp_grp = [float(sum(exp_raw[:4])), float(sum(exp_raw[4:7])), float(exp_raw[7])]
    chi2, p_val = stats.chisquare(obs_grp, f_exp=exp_grp, ddof=1)

    return {
        "n_stints": len(soj),
        "media_voltas": float(soj.mean()),
        "p_geom": float(p_hat),
        "pct_fica_8_voltas": float((soj >= 8).mean() * 100.0),
        "pct_esp_geom_8_voltas": float(((1.0 - p_hat) ** 7) * 100.0),
        "obs_grp": obs_grp,
        "exp_grp": [round(x, 1) for x in exp_grp],
        "chi2": float(chi2),
        "df": 1,
        "p_value": float(p_val),
    }


# ---------------------------------------------------------------------------
# Upgrade 2: Análise Espectral de Cadeias Não-Reversíveis
# ---------------------------------------------------------------------------
def estimar_matriz_agregada_4estados(df: pd.DataFrame) -> np.ndarray:
    """Estima matriz empírica 4x4 sobre os blocos {1-8, 9-16, 17-24, 25+}."""
    valid = df[
        (df["NextLap"] == df["LapNumber"] + 1)
        & (df["LapNumber"] <= df["TotalLaps"] - mp.JANELA_FIM_CORRIDA)
    ].copy()

    def to_b(age_arr: np.ndarray) -> np.ndarray:
        return np.where(
            age_arr <= 8, 0, np.where(age_arr <= 16, 1, np.where(age_arr <= 24, 2, 3))
        )

    cur_b = to_b(valid["StintLap"].to_numpy(dtype=float))
    next_age = np.where(valid["TyrePit"], 1.0, valid["StintLap"].to_numpy(dtype=float) + 1.0)
    next_b = to_b(next_age)

    C = np.zeros((4, 4), dtype=float)
    np.add.at(C, (cur_b, next_b), 1.0)
    keep = C.sum(axis=1) > 0
    C = C[np.ix_(keep, keep)]
    return C / C.sum(axis=1, keepdims=True)


def analisar_espectro(P: np.ndarray, pi: np.ndarray, nome: str) -> dict:
    """
    Calcula os autovalores de P^T, identifica o par subdominante complexo lambda_2 = r * exp(i*theta),
    e extrai gap espectral (gamma = 1 - |lambda_2|), tempo de relaxação (1/gamma) e
    período de oscilação (2*pi/|theta|) comparando com E[stint] = 1/pi_1.
    """
    eigs = np.linalg.eigvals(P.T)
    eigs_sorted = np.array(sorted(eigs, key=lambda z: -abs(z)))

    # Primeiro autovalor estritamente subdominante (|lambda| < 1 - 1e-9)
    sub = [z for z in eigs_sorted if abs(z) < 1.0 - 1e-8]
    lam2 = sub[0]
    r2 = float(abs(lam2))
    gamma = 1.0 - r2
    t_relax = 1.0 / gamma if gamma > 0 else np.inf

    # Par complexo dominante responsável pelas ondas de pit stop
    sub_complex = [z for z in sub if abs(z.imag) > 1e-6]
    if sub_complex:
        lam_osc = sub_complex[0]
        theta = abs(float(np.angle(lam_osc)))
        periodo = float(2.0 * np.pi / theta)
    else:
        lam_osc = lam2
        theta = 0.0
        periodo = np.inf

    return {
        "nome": nome,
        "eigs": eigs_sorted,
        "lam2": lam2,
        "abs_lam2": r2,
        "theta_rad": theta,
        "theta_deg": float(np.degrees(theta)),
        "gap_espectral": gamma,
        "t_relax": t_relax,
        "periodo_osc": periodo,
        "e_stint": float(1.0 / pi[0]),
    }


def plotar_espectro_autovalores(esp_sakhir: dict, esp_monza: dict, esp_4st_monza: dict) -> None:
    """Salva graficos/espectro_autovalores.png no disco unitário complexo."""
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))

    ang = np.linspace(0, 2 * np.pi, 400)
    paineis = [
        (axes[0], esp_sakhir, "#1f77b4", "Sakhir (23×23 por Idade)"),
        (axes[1], esp_monza, "#d62728", "Monza (33×33 por Idade) vs. 4 Estados"),
    ]

    for idx, (ax, esp, cor, titulo) in enumerate(paineis):
        ax.plot(np.cos(ang), np.sin(ang), color="#333333", lw=1.2, ls="--", label="Círculo unitário |z|=1")
        ax.axhline(0, color="#aaaaaa", lw=0.7)
        ax.axvline(0, color="#aaaaaa", lw=0.7)

        eigs = esp["eigs"]
        ax.scatter(
            eigs.real,
            eigs.imag,
            s=42,
            color=cor,
            alpha=0.82,
            edgecolors="white",
            linewidth=0.6,
            zorder=4,
            label=f"Idade exata (n={len(eigs)})",
        )

        # Destaca lambda_1 = 1 e par complexo dominante lambda_2
        ax.scatter([1.0], [0.0], s=85, color="black", marker="*", zorder=6, label="λ₁ = 1 (estacionária)")
        lam2 = esp["lam2"]
        ax.scatter(
            [lam2.real, lam2.real],
            [abs(lam2.imag), -abs(lam2.imag)],
            s=95,
            facecolors="none",
            edgecolors="#ff7f0e",
            linewidth=2.0,
            zorder=7,
            label=f"λ₂ = {lam2.real:.2f}±{abs(lam2.imag):.2f}i",
        )
        ax.plot([0, lam2.real], [0, abs(lam2.imag)], color="#ff7f0e", lw=1.4, ls=":")

        if idx == 1:
            e4 = esp_4st_monza["eigs"]
            ax.scatter(
                e4.real,
                e4.imag,
                s=65,
                color="#2ca02c",
                marker="s",
                alpha=0.9,
                zorder=5,
                label="Agregada 4 estados",
            )

        info = (
            f"|λ₂| = {esp['abs_lam2']:.4f}\n"
            f"Gap γ = {esp['gap_espectral']:.4f}\n"
            f"t_relax = {esp['t_relax']:.2f} voltas\n"
            f"Período 2π/|θ| = {esp['periodo_osc']:.2f}v\n"
            f"E[stint] = 1/π₁ = {esp['e_stint']:.2f}v"
        )
        ax.text(
            -1.50,
            -1.20,
            info,
            fontsize=8.0,
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.95),
        )

        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_xlabel("Re(λ)")
        ax.set_ylabel("Im(λ)")
        ax.set_xlim(-1.55, 1.18)
        ax.set_ylim(-1.26, 1.26)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    fig.suptitle(
        "Espectro de Autovalores no Disco Unitário: Cadeias Não-Reversíveis Geram Ondas de Pit Stop",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = GRAFICOS_DIR / "espectro_autovalores.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Upgrade 3: Validação Estatística do Safety Car nas 173 Corridas
# ---------------------------------------------------------------------------
def _g2_anderson_goodman_homogeneity(blocks: list[np.ndarray], rows: tuple[int, ...] = (0, 1)) -> tuple[float, int]:
    """Teste razão de verossimilhança G^2 de Anderson-Goodman entre K blocos de transições 2x2."""
    pooled = sum(blocks)
    row_pooled = pooled.sum(axis=1)
    g2 = 0.0
    for blk in blocks:
        rb = blk.sum(axis=1)
        for i in rows:
            for j in (0, 1):
                obs = int(blk[i, j])
                if obs > 0 and rb[i] > 0 and row_pooled[i] > 0 and pooled[i, j] > 0:
                    exp = rb[i] * pooled[i, j] / row_pooled[i]
                    g2 += 2.0 * obs * np.log(obs / exp)
    df = (len(blocks) - 1) * len(rows)
    return float(g2), int(df)


def analisar_safety_car_173_corridas(race_status_path: Path = DATA_DIR / "race_level_laps_2018_2025.csv") -> dict:
    """
    Executa a validação estatística completa da cadeia de 2 estados {0: Verde, 1: SC/VSC}
    em todas as 173 corridas (2018-2025), isolando voltas de Bandeira Vermelha ('5').
    """
    rs = pd.read_csv(race_status_path)
    rs["LapNumber"] = rs["LapNumber"].astype(int)

    counts = np.zeros((2, 2), dtype=int)
    c_open = np.zeros((2, 2), dtype=int)   # Voltas 1-3 (caos de largada)
    c_rest = np.zeros((2, 2), dtype=int)   # Voltas > 3
    n_ijk = np.zeros((2, 2, 2), dtype=int)
    spells: list[int] = []

    for _, grp in rs.groupby("RaceId", sort=False):
        grp = grp.sort_values("LapNumber")
        s = grp["SC_VSC_Leader"].to_numpy(dtype=int)
        laps = grp["LapNumber"].to_numpy(dtype=int)
        red = grp["HasRed_AnyDriver"].to_numpy(dtype=int)

        for t in range(len(s) - 1):
            if laps[t + 1] == laps[t] + 1 and red[t] == 0 and red[t + 1] == 0:
                counts[s[t], s[t + 1]] += 1
                if laps[t] <= 3:
                    c_open[s[t], s[t + 1]] += 1
                else:
                    c_rest[s[t], s[t + 1]] += 1

        for t in range(len(s) - 2):
            if (
                laps[t + 1] == laps[t] + 1
                and laps[t + 2] == laps[t + 1] + 1
                and red[t] == 0
                and red[t + 1] == 0
                and red[t + 2] == 0
            ):
                n_ijk[s[t], s[t + 1], s[t + 2]] += 1

        cur = 0
        for t in range(len(s)):
            if s[t] == 1 and red[t] == 0:
                cur += 1
            else:
                if cur > 0:
                    spells.append(cur)
                    cur = 0
        if cur > 0:
            spells.append(cur)

    P = counts / counts.sum(axis=1, keepdims=True)
    P_open = c_open / c_open.sum(axis=1, keepdims=True)
    P_rest = c_rest / c_rest.sum(axis=1, keepdims=True)

    # 1. Ordem 0 vs Ordem 1
    n_tot = counts.sum()
    rsum, csum = counts.sum(axis=1), counts.sum(axis=0)
    g2_01 = 2.0 * sum(
        counts[i, j] * np.log(counts[i, j] * n_tot / (rsum[i] * csum[j]))
        for i in (0, 1)
        for j in (0, 1)
        if counts[i, j] > 0
    )
    p_01 = float(stats.chi2.sf(g2_01, df=1))

    # 2. Ordem 1 vs Ordem 2
    n_ij = n_ijk.sum(axis=2)
    n_jk = n_ijk.sum(axis=0)
    n_j = n_ijk.sum(axis=(0, 2))
    g2_12 = 0.0
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                obs = n_ijk[i, j, k]
                if obs > 0 and n_j[j] > 0 and n_ij[i, j] > 0 and n_jk[j, k] > 0:
                    exp = (n_ij[i, j] * n_jk[j, k]) / n_j[j]
                    g2_12 += 2.0 * obs * np.log(obs / exp)
    p_12 = float(stats.chi2.sf(g2_12, df=2))

    # 3. Homogeneidade temporal (Voltas 1-3 vs Voltas > 3)
    g2_hom_full, df_hom_full = _g2_anderson_goodman_homogeneity([c_open, c_rest], rows=(0, 1))
    p_hom_full = float(stats.chi2.sf(g2_hom_full, df=df_hom_full))
    g2_hom_trig, df_hom_trig = _g2_anderson_goodman_homogeneity([c_open, c_rest], rows=(0,))
    p_hom_trig = float(stats.chi2.sf(g2_hom_trig, df=df_hom_trig))

    # 4. Duração dos episódios vs Distribuição Geométrica
    sp = np.asarray(spells, dtype=int)
    mean_sp = float(sp.mean())
    var_sp = float(sp.var(ddof=1))
    p_exit = 1.0 / mean_sp
    geom_var = mean_sp * (mean_sp - 1.0)
    dispersion_ratio = var_sp / geom_var

    obs_sp = [int((sp == k).sum()) for k in range(1, 7)] + [int((sp >= 7).sum())]
    exp_sp = (
        np.array([p_exit * ((1.0 - p_exit) ** (k - 1)) for k in range(1, 7)] + [(1.0 - p_exit) ** 6])
        * len(sp)
    )
    chi2_sp, p_sp = stats.chisquare(obs_sp, f_exp=exp_sp, ddof=1)

    # Sanity check em Sakhir e Monza secos
    circuit_checks = {}
    for circ in ("Sakhir", "Monza"):
        sub = rs[(rs["Circuit"] == circ) & (rs["IsDryRace"])]
        c_c = np.zeros((2, 2), dtype=int)
        for _, grp in sub.groupby("RaceId", sort=False):
            grp = grp.sort_values("LapNumber")
            s = grp["SC_VSC_Leader"].to_numpy(dtype=int)
            laps = grp["LapNumber"].to_numpy(dtype=int)
            red = grp["HasRed_AnyDriver"].to_numpy(dtype=int)
            ok = (laps[1:] == laps[:-1] + 1) & (red[:-1] == 0) & (red[1:] == 0)
            np.add.at(c_c, (s[:-1][ok], s[1:][ok]), 1)
        P_c = c_c / c_c.sum(axis=1, keepdims=True)
        circuit_checks[circ] = {
            "races": int(sub["RaceId"].nunique()),
            "counts": c_c,
            "P": P_c,
        }

    return {
        "n_races": int(rs["RaceId"].nunique()),
        "n_transitions": int(n_tot),
        "counts": counts,
        "P": P,
        "c_open": c_open,
        "P_open": P_open,
        "c_rest": c_rest,
        "P_rest": P_rest,
        "g2_01": float(g2_01),
        "p_01": p_01,
        "g2_12": float(g2_12),
        "p_12": p_12,
        "g2_hom_full": g2_hom_full,
        "df_hom_full": df_hom_full,
        "p_hom_full": p_hom_full,
        "g2_hom_trig": g2_hom_trig,
        "df_hom_trig": df_hom_trig,
        "p_hom_trig": p_hom_trig,
        "n_spells": len(sp),
        "mean_spell": mean_sp,
        "var_spell": var_sp,
        "geom_var": float(geom_var),
        "dispersion_ratio": float(dispersion_ratio),
        "obs_spell_bins": obs_sp,
        "exp_spell_bins": [round(float(x), 1) for x in exp_sp],
        "chi2_spell": float(chi2_sp),
        "df_spell": len(obs_sp) - 2,
        "p_spell": float(p_sp),
        "circuit_checks": circuit_checks,
    }


def main() -> None:
    df_all = pd.read_parquet(DATA_DIR / "driver_laps_2018_2025.parquet")

    espectros = {}
    espectros_4st = {}

    print("=" * 80)
    print("UPGRADE 1: PROVA FORMAL DE KEMENY-SNELL (1976) & PERMANÊNCIA GEOMÉTRICA")
    print("=" * 80)
    for circ, n_voltas in mp.CIRCUITOS:
        df = mp.carregar_voltas_circuito(df_all, circ)
        A_max, h, P = mp.estimar_cadeia_renovacao(df)
        analise = mp.analisar_markov(P, h, n_voltas)

        print(f"\n--- {circ} (A_max={A_max}) ---")
        ks_df = verificar_kemeny_snell(P, A_max)
        print(ks_df.round(4).to_string(index=False))

        geom_res = testar_permanencia_geometrica_bloco(df)
        print(
            f"Teste Qui-Quadrado Geométrica em Novo (1-8) [n={geom_res['n_stints']} stints]: "
            f"obs={geom_res['obs_grp']} vs exp={geom_res['exp_grp']} | "
            f"chi2={geom_res['chi2']:.1f}, df={geom_res['df']}, p={geom_res['p_value']:.2e} | "
            f"Ficam 8 voltas: {geom_res['pct_fica_8_voltas']:.1f}% real vs {geom_res['pct_esp_geom_8_voltas']:.1f}% Geom."
        )

        espectros[circ] = analisar_espectro(P, analise["pi"], f"{circ} ({A_max}x{A_max})")
        P4 = estimar_matriz_agregada_4estados(df)
        pi4 = np.linalg.matrix_power(P4, 2000)[0]
        espectros_4st[circ] = analisar_espectro(P4, pi4, f"{circ} 4-estados ({P4.shape[0]}x{P4.shape[0]})")

    print("\n" + "=" * 80)
    print("UPGRADE 2: ANÁLISE ESPECTRAL DE CADEIAS NÃO-REVERSÍVEIS")
    print("=" * 80)
    esp_rows = []
    for key, is_age in [
        (espectros["Sakhir"], True),
        (espectros["Monza"], True),
        (espectros_4st["Sakhir"], False),
        (espectros_4st["Monza"], False),
    ]:
        esp_rows.append(
            {
                "Cadeia": key["nome"],
                "lambda_2": f"{key['lam2'].real:+.4f}{key['lam2'].imag:+.4f}i",
                "|lambda_2|": key["abs_lam2"],
                "Gap_gamma": key["gap_espectral"],
                "t_relax (v)": key["t_relax"],
                "Periodo_2pi/theta (v)": key["periodo_osc"],
                "E[stint]_1/pi1 (v)": f"{key['e_stint']:.2f}" if is_age else "—",
            }
        )
    print(pd.DataFrame(esp_rows).round(4).to_string(index=False))
    plotar_espectro_autovalores(espectros["Sakhir"], espectros["Monza"], espectros_4st["Monza"])
    print(f"Gráfico salvo em: {GRAFICOS_DIR / 'espectro_autovalores.png'}")

    print("\n" + "=" * 80)
    print("UPGRADE 3: VALIDAÇÃO ESTATÍSTICA DO SAFETY CAR / VSC (173 CORRIDAS)")
    print("=" * 80)
    sc = analisar_safety_car_173_corridas()
    print(f"Amostra: {sc['n_races']} corridas | {sc['n_transitions']:,} transições consecutivas (sem Red Flag)")
    print("Matriz de Transição Global P(SC_{t+1} | SC_t):")
    print(pd.DataFrame(sc["P"], index=["Verde (0)", "SC/VSC (1)"], columns=["Verde (0)", "SC/VSC (1)"]).round(4))
    print(
        f"\n1) Anderson-Goodman Ordem 0 vs 1: G2 = {sc['g2_01']:.2f}, df = 1, p = {sc['p_01']:.2e}"
    )
    print(
        f"2) Anderson-Goodman Ordem 1 vs 2: G2 = {sc['g2_12']:.2f}, df = 2, p = {sc['p_12']:.2e}"
    )
    print(
        f"3) Homogeneidade Temporal (Voltas 1-3 vs >3):\n"
        f"     P(SC|Verde) Voltas 1-3 = {sc['P_open'][0,1]:.4f} ({sc['c_open'][0,1]}/{sc['c_open'][0].sum()}) vs "
        f"Voltas >3 = {sc['P_rest'][0,1]:.4f} ({sc['c_rest'][0,1]}/{sc['c_rest'][0].sum()})\n"
        f"     G2 completo (2 linhas) = {sc['g2_hom_full']:.2f} (df={sc['df_hom_full']}, p={sc['p_hom_full']:.2e}) | "
        f"G2 gatilho P(SC|Verde) = {sc['g2_hom_trig']:.2f} (df={sc['df_hom_trig']}, p={sc['p_hom_trig']:.2e})"
    )
    print(
        f"4) Duração dos {sc['n_spells']} episódios SC/VSC vs. Geométrica:\n"
        f"     Média = {sc['mean_spell']:.2f}v | Var empírica = {sc['var_spell']:.2f} vs "
        f"Var Geométrica = {sc['geom_var']:.2f} (razão D = {sc['dispersion_ratio']:.3f}, subdispersão)\n"
        f"     Bins [1..6, >=7] obs = {sc['obs_spell_bins']} vs exp = {sc['exp_spell_bins']}\n"
        f"     Chi2 = {sc['chi2_spell']:.2f}, df = {sc['df_spell']}, p = {sc['p_spell']:.2e}"
    )
    print("\nSanity check por circuito (corridas secas):")
    for circ, info in sc["circuit_checks"].items():
        print(
            f"  {circ} ({info['races']} corridas secas): P(SC|Verde)={info['P'][0,1]:.4f}, "
            f"P(SC|SC)={info['P'][1,1]:.4f}, contagens={info['counts'].tolist()}"
        )


if __name__ == "__main__":
    main()

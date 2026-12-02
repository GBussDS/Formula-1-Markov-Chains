"""Cadeia de Markov de Renovação por idade do pneu para estratégias de pit stop na F1."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CIRCUITOS = [("Sakhir", 57), ("Monza", 53)]  # (Circuito, voltas padrão da corrida)
DATA_PATH = Path(__file__).resolve().parent / "data" / "driver_laps_2018_2025.parquet"
FUEL_EFFECT_S_PER_LAP = 0.055
JANELA_FIM_CORRIDA = 5  # Últimas voltas em que quase ninguém para nos boxes
MACRO_NOMES = ["Novo (1-8)", "Usado (9-18)", "Desgastado (19+)", "Pit"]


def carregar_voltas_circuito(df_all: pd.DataFrame, circuito: str) -> pd.DataFrame:
    """Filtra voltas secas e sem bandeira vermelha, calculando idade no stint e troca real."""
    mask = (
        (df_all["Circuit"] == circuito)
        & (df_all["IsDryRace"] == True)
        & (~df_all["is_wet_lap"].astype(bool))
        & (df_all["HasRed"] == 0)
        & df_all["Stint"].notna()
    )
    df = df_all.loc[mask].sort_values(["RaceId", "Driver", "LapNumber"]).copy()
    df["StintLap"] = df.groupby(["RaceId", "Driver", "Stint"]).cumcount() + 1
    df["NextStint"] = df.groupby(["RaceId", "Driver"])["Stint"].shift(-1)
    df["NextLap"] = df.groupby(["RaceId", "Driver"])["LapNumber"].shift(-1)
    df["TyrePit"] = (
        (df["NextLap"] == df["LapNumber"] + 1) & (df["NextStint"] > df["Stint"])
    ).fillna(False)
    return df.reset_index(drop=True)


def estimar_cadeia_renovacao(df: pd.DataFrame):
    """Estima taxa de parada h(a) por idade do pneu e a matriz de transição P (A_max x A_max)."""
    valid = df[
        (df["NextLap"] == df["LapNumber"] + 1)
        & (df["LapNumber"] <= df["TotalLaps"] - JANELA_FIM_CORRIDA)
    ].copy()

    A_max = int(np.percentile(valid["StintLap"], 98))
    valid["age"] = valid["StintLap"].clip(upper=A_max).astype(int)
    grp = (
        valid.groupby("age")["TyrePit"]
        .agg(["sum", "count"])
        .reindex(range(1, A_max + 1), fill_value=0)
    )

    counts = grp["count"].to_numpy()
    pits = grp["sum"].to_numpy()
    h = np.zeros(A_max, dtype=float)
    for a in range(A_max):
        lo, hi = max(0, a - 1), min(A_max, a + 2)
        while counts[lo:hi].sum() < 25 and (lo > 0 or hi < A_max):
            lo = max(0, lo - 1)
            hi = min(A_max, hi + 1)
        h[a] = pits[lo:hi].sum() / counts[lo:hi].sum()

    P = np.zeros((A_max, A_max), dtype=float)
    for a in range(A_max):
        P[a, 0] = h[a]
        P[a, min(a + 1, A_max - 1)] += 1.0 - h[a]

    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-9), "Linhas de P devem somar 1."
    assert (P >= 0).all(), "Probabilidades devem ser não negativas."
    assert h[-1] > 0, "Taxa de parada na idade máxima deve ser positiva."
    return A_max, h, P


def analisar_markov(P: np.ndarray, h: np.ndarray, n_voltas: int) -> dict:
    """Calcula distribuição estacionária, cadeia absorvente N=(I-Q)^-1 e evolução v0 P^n."""
    A_max = len(h)
    pi = np.linalg.matrix_power(P, 2000)[0]
    pi /= pi.sum()
    assert np.isclose(pi.sum(), 1.0), "Distribuição estacionária deve somar 1."
    assert np.allclose(pi @ P, pi, atol=1e-6), "pi deve satisfazer pi @ P = pi."

    # Cadeia absorvente até o próximo pit stop: Q contém apenas transições de permanência na pista
    Q = np.zeros_like(P)
    for a in range(A_max):
        Q[a, min(a + 1, A_max - 1)] = 1.0 - h[a]
    N = np.linalg.inv(np.eye(A_max) - Q)
    voltas_ate_pit = N.sum(axis=1)

    assert np.isclose(
        voltas_ate_pit[0], 1.0 / pi[0], rtol=1e-4
    ), "Identidade de renovação: E[stint] deve igualar 1 / pi_1."
    assert (
        voltas_ate_pit[0] > voltas_ate_pit[9] > voltas_ate_pit[19] > 0
    ), "Esperado: Novo > Usado > Desgastado até o pit."

    v = np.zeros(A_max, dtype=float)
    v[0] = 1.0  # Volta 1 começa com pneu novo (idade = 1)
    evolucao_macro = []
    for _ in range(n_voltas):
        evolucao_macro.append(
            [
                float(v[:8].sum()),
                float(v[8:18].sum()),
                float(v[18:].sum()),
                float(v @ h),
            ]
        )
        v = v @ P

    return {
        "pi": pi,
        "N": N,
        "voltas_ate_pit": voltas_ate_pit,
        "evolucao_macro": np.array(evolucao_macro),
    }


def calcular_evolucao_empirica(df: pd.DataFrame, n_voltas: int) -> np.ndarray:
    """Calcula as proporções reais observadas por volta (Novo, Usado, Desgastado, Pit)."""
    linhas = []
    for lap in range(1, n_voltas + 1):
        sub = df[df["LapNumber"] == lap]
        if sub.empty:
            linhas.append([np.nan, np.nan, np.nan, np.nan])
            continue
        linhas.append(
            [
                float((sub["StintLap"] <= 8).mean()),
                float(((sub["StintLap"] > 8) & (sub["StintLap"] <= 18)).mean()),
                float((sub["StintLap"] > 18).mean()),
                float(sub["TyrePit"].mean()),
            ]
        )
    return np.array(linhas)


def estimar_custos(df: pd.DataFrame):
    """Estima degradação contínua intra-stint (s/volta) e perda líquida de um pit stop."""
    verdes = df[
        (df["TrackStatusStr"] == "1")
        & (df["LapNumber"] > 1)
        & df["PitInTime_sec"].isna()
        & df["PitOutTime_sec"].isna()
        & df["LapTime_sec"].notna()
        & df["IsAccurate"].astype(bool)
        & (~df["Deleted"].astype(bool))
    ].copy()

    limpas = []
    medianas_verdes = {}
    for race_id, sub in verdes.groupby("RaceId"):
        med = sub["LapTime_sec"].median()
        medianas_verdes[race_id] = med
        limpas.append(sub[sub["LapTime_sec"] <= med + 5.0].copy())

    df_limpas = pd.concat(limpas, ignore_index=True)
    df_limpas["TSC"] = df_limpas["LapTime_sec"] - FUEL_EFFECT_S_PER_LAP * (
        df_limpas["TotalLaps"] - df_limpas["LapNumber"]
    )
    stint_sizes = df_limpas.groupby(["RaceId", "Driver", "Stint"])["LapTime_sec"].transform(
        "count"
    )
    df_fe = df_limpas[stint_sizes >= 4].copy()
    grp_keys = ["RaceId", "Driver", "Stint"]
    x_dm = df_fe["StintLap"] - df_fe.groupby(grp_keys)["StintLap"].transform("mean")
    y_dm = df_fe["TSC"] - df_fe.groupby(grp_keys)["TSC"].transform("mean")
    deg_slope = float((x_dm * y_dm).sum() / (x_dm**2).sum())
    assert deg_slope > 0, "Degradação intra-stint deve ser positiva."

    perdas = []
    for race_id, sub in df.groupby("RaceId"):
        med = medianas_verdes.get(race_id)
        if med is None:
            continue
        in_laps = sub[(sub["TrackStatusStr"] == "1") & sub["PitInTime_sec"].notna()][
            "LapTime_sec"
        ].dropna()
        out_laps = sub[(sub["TrackStatusStr"] == "1") & sub["PitOutTime_sec"].notna()][
            "LapTime_sec"
        ].dropna()
        if not in_laps.empty and not out_laps.empty:
            perda = float((in_laps.median() - med) + (out_laps.median() - med))
            if 10.0 <= perda <= 40.0:
                perdas.append(perda)

    perda_pit = float(np.mean(perdas))
    tempo_base = float(df_limpas["LapTime_sec"].median())
    return deg_slope, perda_pit, tempo_base


def avaliar_estrategias(
    h: np.ndarray, deg_slope: float, perda_pit: float, n_voltas: int
) -> pd.DataFrame:
    """Compara o tempo extra esperado (degradação + pit stops) sob 4 políticas."""
    A_max = len(h)
    # Estende o estado de idade até n_voltas para a degradação não congelar em A_max
    h_ext = np.array([h[min(a, A_max - 1)] for a in range(n_voltas)], dtype=float)
    c_age = np.array([deg_slope * a for a in range(n_voltas)], dtype=float)
    politicas = [
        ("Real (1.0x)", 1.0),
        ("Agressiva (1.8x)", 1.8),
        ("Conservadora (0.5x)", 0.5),
        ("Sem Parar (0 pits*)", 0.0),
    ]

    linhas = []
    for nome, mult in politicas:
        h_pol = np.clip(h_ext * mult, 0.0, 1.0)
        v = np.zeros(n_voltas, dtype=float)
        v[0] = 1.0
        tempo_extra = 0.0
        pits_esp = 0.0

        for t in range(1, n_voltas + 1):
            ht = np.zeros(n_voltas) if t > n_voltas - JANELA_FIM_CORRIDA else h_pol
            tempo_extra += float(v @ (c_age + perda_pit * ht))
            pits_esp += float(v @ ht)
            vn = np.zeros(n_voltas, dtype=float)
            vn[0] = float(v @ ht)
            for a in range(n_voltas):
                vn[min(a + 1, n_voltas - 1)] += v[a] * (1.0 - ht[a])
            v = vn

        if mult > 0:
            h_q = np.clip(h * mult, 0.0, 1.0)
            Q_pol = np.zeros((A_max, A_max), dtype=float)
            for a in range(A_max):
                Q_pol[a, min(a + 1, A_max - 1)] = 1.0 - h_q[a]
            vida_stint = float(np.linalg.inv(np.eye(A_max) - Q_pol).sum(axis=1)[0])
        else:
            vida_stint = np.nan

        linhas.append(
            {
                "Estrategia": nome,
                "Tempo_Extra_s": tempo_extra,
                "Pits_Esperados": pits_esp,
                "Voltas_Ate_Pit_Novo": vida_stint,
            }
        )

    df_est = pd.DataFrame(linhas)
    base_real = df_est.loc[df_est["Estrategia"] == "Real (1.0x)", "Tempo_Extra_s"].iloc[0]
    df_est["Delta_vs_Real_s"] = df_est["Tempo_Extra_s"] - base_real
    return df_est


def simular_monte_carlo(
    df: pd.DataFrame, h: np.ndarray, n_voltas: int, n_sim: int = 2000, seed: int = 42
):
    """Simula n_sim corridas via Cadeia de Renovação (sem paradas nas últimas 5 voltas)."""
    rng = np.random.default_rng(seed)
    A_max = len(h)
    pits_sim = np.zeros(n_sim, dtype=int)

    for k in range(n_sim):
        a = 0
        pits = 0
        for t in range(1, n_voltas):
            ht = 0.0 if t > n_voltas - JANELA_FIM_CORRIDA else h[a]
            if rng.random() < ht:
                pits += 1
                a = 0
            else:
                a = min(a + 1, A_max - 1)
        pits_sim[k] = pits

    resumo_piloto = (
        df.groupby(["RaceId", "Driver"])
        .agg(
            voltas=("LapNumber", "max"),
            total=("TotalLaps", "max"),
            pits=("TyrePit", "sum"),
        )
        .reset_index()
    )
    completaram = resumo_piloto[resumo_piloto["voltas"] >= 0.9 * resumo_piloto["total"]]
    pits_reais = completaram["pits"].to_numpy(dtype=int)
    return pits_sim, pits_reais


def gerar_graficos(resultados: list[dict]) -> None:
    """Salva os 3 gráficos comparativos (Sakhir vs. Monza) na pasta graficos/."""
    os.makedirs("graficos", exist_ok=True)
    cores_circ = {"Sakhir": "#1f77b4", "Monza": "#d62728"}

    # 1. Taxa de parada h(a) e voltas esperadas até o pit stop via N = (I - Q)^-1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for res in resultados:
        circ = res["circuito"]
        idades = np.arange(1, res["A_max"] + 1)
        ax1.plot(
            idades,
            res["h"] * 100,
            marker="o",
            ms=3.5,
            lw=2,
            color=cores_circ[circ],
            label=f"{circ} ({res['n_corridas']} corridas)",
        )
        ax2.plot(
            idades,
            res["analise"]["voltas_ate_pit"],
            marker="o",
            ms=3.5,
            lw=2,
            color=cores_circ[circ],
            label=f"{circ}: E[stint]={res['analise']['voltas_ate_pit'][0]:.1f} voltas",
        )

    ax1.set_title("Taxa Empírica de Pit Stop por Idade do Pneu h(a)")
    ax1.set_xlabel("Idade do Pneu no Stint (voltas)")
    ax1.set_ylabel("Probabilidade de Parar na Volta (%)")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.set_title("Voltas Esperadas até o Próximo Pit — N = (I - Q)⁻¹")
    ax2.set_xlabel("Idade Atual do Pneu (voltas)")
    ax2.set_ylabel("Voltas Restantes Esperadas")
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    fig.savefig("graficos/hazard_e_voltas_ate_pit.png", dpi=180)
    plt.close(fig)

    # 2. Evolução das probabilidades ao longo da corrida: Modelo v0 P^n vs. Dados Reais
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    cores_est = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]
    for ax, res in zip(axes, resultados):
        voltas = np.arange(1, res["n_voltas"] + 1)
        evo_mod = res["analise"]["evolucao_macro"]
        evo_real = res["evolucao_real"]
        for i, nome in enumerate(MACRO_NOMES):
            ax.plot(voltas, evo_mod[:, i], color=cores_est[i], lw=2.2, label=nome)
            ax.plot(voltas, evo_real[:, i], color=cores_est[i], lw=1.4, ls="--", alpha=0.65)
        ax.set_title(f"{res['circuito']} ({res['n_voltas']} voltas)")
        ax.set_xlabel("Volta da Corrida (t)")
        ax.set_xlim(1, res["n_voltas"])
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[0].set_ylabel("Proporção / Probabilidade")
    fig.suptitle(
        "Evolução ao Longo da Corrida — Sólida: Cadeia de Markov (v₀Pⁿ) | Tracejada: Dados Reais",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("graficos/evolucao_estados.png", dpi=180)
    plt.close(fig)

    # 3. Comparação de estratégias + validação Monte Carlo (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    cores_pol = ["#4c72b0", "#dd8452", "#55a868", "#8172b3"]
    categorias = ["0", "1", "2", "3", "4+"]
    x = np.arange(len(categorias))

    for row_idx, res in enumerate(resultados):
        ax1, ax2 = axes[row_idx]
        df_est = res["df_est"]
        deltas = df_est["Delta_vs_Real_s"]
        barras = ax1.bar(range(len(df_est)), deltas, color=cores_pol, width=0.52)
        ax1.axhline(0, color="black", lw=1)
        ax1.set_xticks(range(len(df_est)))
        ax1.set_xticklabels(["Real\n(1.0x)", "Agressiva\n(1.8x)", "Conservadora\n(0.5x)", "Sem Parar\n(0 pits*)"])
        ax1.set_ylabel("Diferença vs. Real (s)")
        ax1.set_title(
            f"{res['circuito']} — Estratégias (deg={res['deg_slope']:.3f}s/v, pit={res['perda_pit']:.1f}s)"
        )
        ax1.grid(axis="y", alpha=0.25)
        span = max(deltas.max() - deltas.min(), 10.0)
        ax1.set_ylim(deltas.min() - 0.30 * span, deltas.max() + 0.35 * span)
        for barra, (_, row) in zip(barras, df_est.iterrows()):
            y = barra.get_height()
            offset = 0.04 * span if y >= 0 else -0.04 * span
            va = "bottom" if y >= 0 else "top"
            ax1.text(
                barra.get_x() + barra.get_width() / 2,
                y + offset,
                f"{y:+.1f}s\n({row['Pits_Esperados']:.2f} pits)",
                ha="center",
                va=va,
                fontsize=8.3,
            )

        pits_reais = res["pits_reais"]
        pits_sim = res["pits_sim"]
        freq_real = [
            np.mean(pits_reais == k) * 100 if k < 4 else np.mean(pits_reais >= 4) * 100
            for k in range(5)
        ]
        freq_sim = [
            np.mean(pits_sim == k) * 100 if k < 4 else np.mean(pits_sim >= 4) * 100
            for k in range(5)
        ]
        ax2.bar(
            x - 0.18,
            freq_real,
            width=0.36,
            label=f"Real (média={pits_reais.mean():.2f})",
            color="#4c72b0",
        )
        ax2.bar(
            x + 0.18,
            freq_sim,
            width=0.36,
            label=f"Monte Carlo (média={pits_sim.mean():.2f})",
            color="#dd8452",
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(categorias)
        ax2.set_xlabel("Pit Stops na Corrida")
        ax2.set_ylabel("Frequência (%)")
        ax2.set_title(f"{res['circuito']} — Real vs. Monte Carlo (2.000 sims)")
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig("graficos/comparacao_estrategias.png", dpi=180)
    plt.close(fig)


def executar_circuito(df_all: pd.DataFrame, circuito: str, n_voltas: int) -> dict:
    """Executa toda a análise da Cadeia de Renovação para uma pista."""
    df = carregar_voltas_circuito(df_all, circuito)
    n_corridas = df["RaceId"].nunique()
    A_max, h, P = estimar_cadeia_renovacao(df)
    analise = analisar_markov(P, h, n_voltas)
    evolucao_real = calcular_evolucao_empirica(df, n_voltas)
    deg_slope, perda_pit, tempo_base = estimar_custos(df)
    df_est = avaliar_estrategias(h, deg_slope, perda_pit, n_voltas)
    pits_sim, pits_reais = simular_monte_carlo(df, h, n_voltas, n_sim=2000)

    print(f"\n{'=' * 74}")
    print(f"CIRCUITO: {circuito.upper()} ({n_corridas} corridas secas, {len(df)} voltas-piloto, A_max={A_max})")
    print(f"{'=' * 74}")

    print("\n1. Parâmetros da Cadeia de Renovação:")
    print(f"   pi_1 (taxa estacionária de pit) : {analise['pi'][0]:.4f}")
    print(f"   Vida média do stint (1 / pi_1)  : {1.0 / analise['pi'][0]:.2f} voltas")

    print("\n2. Voltas Esperadas até o Próximo Pit Stop — N = (I - Q)^-1:")
    print(f"   Saindo de a=1  (Novo)      : {analise['voltas_ate_pit'][0]:.2f} voltas")
    print(f"   Saindo de a=10 (Usado)     : {analise['voltas_ate_pit'][9]:.2f} voltas")
    print(f"   Saindo de a=20 (Desgastado): {analise['voltas_ate_pit'][19]:.2f} voltas")

    print("\n3. Custos Empíricos (bandeira verde, com efeitos fixos por stint):")
    print(f"   Tempo base da volta        : {tempo_base:.2f}s")
    print(f"   Degradação intra-stint     : +{deg_slope:.4f} s/volta")
    print(f"   Perda líquida por pit stop : {perda_pit:.2f}s")

    print(f"\n4. Comparação de Estratégias ({n_voltas} voltas; *0 pits ignora regra dos 2 compostos):")
    print(df_est.round(2).to_string(index=False))

    print("\n5. Validação Monte Carlo (2.000 corridas) vs. Dados Reais:")
    dist_real = [round(float(np.mean(pits_reais == k) * 100), 1) if k < 4 else round(float(np.mean(pits_reais >= 4) * 100), 1) for k in range(5)]
    dist_sim = [round(float(np.mean(pits_sim == k) * 100), 1) if k < 4 else round(float(np.mean(pits_sim >= 4) * 100), 1) for k in range(5)]
    print(f"   Média de pit stops (Real / MC): {pits_reais.mean():.2f} / {pits_sim.mean():.2f}")
    print(f"   Distribuição Real [0,1,2,3,4+] (%): {dist_real}")
    print(f"   Distribuição MC   [0,1,2,3,4+] (%): {dist_sim}")

    return {
        "circuito": circuito,
        "n_voltas": n_voltas,
        "n_corridas": n_corridas,
        "A_max": A_max,
        "h": h,
        "P": P,
        "analise": analise,
        "evolucao_real": evolucao_real,
        "deg_slope": deg_slope,
        "perda_pit": perda_pit,
        "tempo_base": tempo_base,
        "df_est": df_est,
        "pits_sim": pits_sim,
        "pits_reais": pits_reais,
    }


def main() -> None:
    print(f"Lendo base local: {DATA_PATH}")
    df_all = pd.read_parquet(DATA_PATH)
    resultados = [executar_circuito(df_all, circuito, n_voltas) for circuito, n_voltas in CIRCUITOS]

    resumo = pd.DataFrame(
        [
            {
                "Circuito": r["circuito"],
                "Corridas": r["n_corridas"],
                "E[stint]_v": r["analise"]["voltas_ate_pit"][0],
                "Deg_s_volta": r["deg_slope"],
                "Perda_Pit_s": r["perda_pit"],
                "Pits_Real_Med": r["pits_reais"].mean(),
                "Pits_MC_Med": r["pits_sim"].mean(),
            }
            for r in resultados
        ]
    )
    print(f"\n{'=' * 74}")
    print("RESUMO COMPARATIVO ENTRE PISTAS")
    print(f"{'=' * 74}")
    print(resumo.round(3).to_string(index=False))

    gerar_graficos(resultados)
    print(
        "\nGráficos salvos em graficos/: hazard_e_voltas_ate_pit.png, "
        "evolucao_estados.png, comparacao_estrategias.png"
    )


if __name__ == "__main__":
    main()

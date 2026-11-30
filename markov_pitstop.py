"""Demonstração prática de Cadeia de Markov para estratégias de pit stop na F1 (Sakhir vs. Monza)."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ESTADOS = ["Novo", "Usado", "Desgastado", "Pit"]
IDX = {estado: i for i, estado in enumerate(ESTADOS)}
CIRCUITOS = [("Sakhir", 57), ("Monza", 53)]  # (Circuito, voltas padrão da corrida)
DATA_PATH = Path(__file__).resolve().parent / "data" / "driver_laps_2018_2025.parquet"
FUEL_EFFECT_S_PER_LAP = 0.055


def carregar_voltas_circuito(df_all: pd.DataFrame, circuito: str) -> pd.DataFrame:
    """Filtra voltas secas e sem bandeira vermelha de um circuito específico."""
    mask = (
        (df_all["Circuit"] == circuito)
        & (df_all["IsDryRace"] == True)
        & (~df_all["is_wet_lap"].astype(bool))
        & (df_all["HasRed"] == 0)
    )
    return df_all.loc[mask].copy()


def classificar_estado(row) -> str | None:
    """Mapeia cada volta para um dos 4 estados da Cadeia de Markov."""
    if pd.notna(row["PitInTime_sec"]):
        return "Pit"
    if pd.isna(row["TyreLife"]):
        return None
    if row["TyreLife"] <= 8:
        return "Novo"
    if row["TyreLife"] <= 18:
        return "Usado"
    return "Desgastado"


def estimar_matriz_transicao(df: pd.DataFrame):
    """Estima a matriz de transição P (4x4) por contagem de voltas consecutivas."""
    df = df.copy()
    df["Estado"] = df.apply(classificar_estado, axis=1)
    df = df.sort_values(["RaceId", "Driver", "LapNumber"]).reset_index(drop=True)

    contagem = np.zeros((len(ESTADOS), len(ESTADOS)), dtype=int)
    for _, grupo in df.groupby(["RaceId", "Driver"], sort=False):
        laps = grupo["LapNumber"].to_numpy()
        estados = grupo["Estado"].to_numpy()
        for t in range(len(grupo) - 1):
            e_atual, e_prox = estados[t], estados[t + 1]
            if e_atual not in IDX or e_prox not in IDX:
                continue
            if laps[t + 1] == laps[t] + 1:
                contagem[IDX[e_atual], IDX[e_prox]] += 1

    P = contagem / contagem.sum(axis=1, keepdims=True)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-9), "Linhas de P devem somar 1."
    assert (P >= 0).all(), "Probabilidades devem ser não negativas."
    return df, P, contagem


def analisar_markov(P: np.ndarray, n_voltas: int) -> dict:
    """Calcula distribuição estacionária, evolução em n passos e tempo até o pit stop."""
    pi = np.linalg.matrix_power(P, 500)[0]
    pi = pi / pi.sum()
    assert np.isclose(pi.sum(), 1.0), "Distribuição estacionária deve somar 1."
    assert np.allclose(pi @ P, pi, atol=1e-6), "pi deve satisfazer pi @ P = pi."

    v = np.array([1.0, 0.0, 0.0, 0.0])  # Começa na volta 0 com pneu Novo
    evolucao = [v.copy()]
    for _ in range(n_voltas):
        v = v @ P
        evolucao.append(v.copy())
    evolucao = np.array(evolucao)

    # Cadeia absorvente dentro do stint: Pit é absorvente, Q é a submatriz 3x3
    Q = P[:3, :3]
    N = np.linalg.inv(np.eye(3) - Q)
    voltas_ate_pit = N.sum(axis=1)
    assert (voltas_ate_pit > 0).all(), "Tempo esperado até o pit deve ser positivo."
    assert (
        voltas_ate_pit[0] > voltas_ate_pit[1] > voltas_ate_pit[2]
    ), "Esperado: Novo > Usado > Desgastado até o pit."

    return {
        "pi": pi,
        "evolucao": evolucao,
        "N": N,
        "voltas_ate_pit": voltas_ate_pit,
    }


def estimar_tempos_por_estado(df: pd.DataFrame):
    """Estima tempo médio de volta (ajustado por combustível e piloto) e perda no pit."""
    verdes = df[
        (df["TrackStatusStr"] == "1")
        & (df["LapNumber"] > 1)
        & df["PitInTime_sec"].isna()
        & df["PitOutTime_sec"].isna()
        & df["LapTime_sec"].notna()
        & df["IsAccurate"].astype(bool)
        & (~df["Deleted"].astype(bool))
        & df["Estado"].isin(["Novo", "Usado", "Desgastado"])
    ].copy()

    limpas = []
    medianas_verdes = {}
    for race_id, sub in verdes.groupby("RaceId"):
        med = sub["LapTime_sec"].median()
        medianas_verdes[race_id] = med
        sub_limpo = sub[sub["LapTime_sec"] <= med + 5.0].copy()
        limpas.append(sub_limpo)

    df_limpas = pd.concat(limpas, ignore_index=True)
    df_limpas["Tempo_Sem_Comb"] = df_limpas["LapTime_sec"] - FUEL_EFFECT_S_PER_LAP * (
        df_limpas["TotalLaps"] - df_limpas["LapNumber"]
    )
    # Remove efeito fixo de carro/piloto/ano dentro de cada (corrida, piloto)
    df_limpas["Delta_Piloto"] = df_limpas["Tempo_Sem_Comb"] - df_limpas.groupby(
        ["RaceId", "Driver"]
    )["Tempo_Sem_Comb"].transform("mean")

    deltas = df_limpas.groupby("Estado")["Delta_Piloto"].mean()
    tempo_base = float(df_limpas["LapTime_sec"].median())

    tempos = {
        estado: tempo_base + float(deltas[estado] - deltas["Novo"])
        for estado in ["Novo", "Usado", "Desgastado"]
    }

    # Perda líquida do pit stop em bandeira verde = atraso na in-lap + atraso na out-lap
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
    tempos["Pit"] = tempos["Novo"] + perda_pit

    c = np.array([tempos[e] for e in ESTADOS])
    return c, perda_pit


def construir_estrategias(P: np.ndarray) -> dict[str, np.ndarray]:
    """Cria políticas Agressiva e Conservadora alterando apenas as chances de parada."""
    agressiva = P.copy()
    d_usado = min(0.05, agressiva[1, 1] * 0.5)
    agressiva[1, 1] -= d_usado
    agressiva[1, 3] += d_usado
    d_desg = min(0.08, agressiva[2, 2] * 0.5)
    agressiva[2, 2] -= d_desg
    agressiva[2, 3] += d_desg

    conservadora = P.copy()
    for i, frac in [(0, 0.5), (1, 0.5), (2, 0.25)]:
        reducao = conservadora[i, 3] * frac
        conservadora[i, 3] -= reducao
        conservadora[i, i] += reducao

    estrategias = {
        "Real (Observada)": P.copy(),
        "Agressiva (Parar cedo)": agressiva,
        "Conservadora (Estender stint)": conservadora,
    }
    for nome, M in estrategias.items():
        assert np.allclose(M.sum(axis=1), 1.0, atol=1e-9), f"{nome}: linhas não somam 1."
        assert (M >= 0).all(), f"{nome}: probabilidades negativas."
    return estrategias


def avaliar_estrategias(
    estrategias: dict[str, np.ndarray], c: np.ndarray, n_voltas: int
) -> pd.DataFrame:
    """Compara tempo total esperado, paradas esperadas e vida média do stint."""
    linhas = []
    for nome, M in estrategias.items():
        v = np.array([1.0, 0.0, 0.0, 0.0])
        tempo_total = 0.0
        pits_esp = 0.0
        for _ in range(n_voltas):
            tempo_total += float(v @ c)
            pits_esp += float(v[IDX["Pit"]])
            v = v @ M

        vida_stint = float(np.linalg.inv(np.eye(3) - M[:3, :3]).sum(axis=1)[0])
        linhas.append(
            {
                "Estrategia": nome,
                "Tempo_Esperado_s": tempo_total,
                "Pits_Esperados": pits_esp,
                "Voltas_Ate_Pit_Novo": vida_stint,
            }
        )

    df_est = pd.DataFrame(linhas)
    tempo_real = df_est.loc[
        df_est["Estrategia"] == "Real (Observada)", "Tempo_Esperado_s"
    ].iloc[0]
    df_est["Delta_vs_Real_s"] = df_est["Tempo_Esperado_s"] - tempo_real
    return df_est


def simular_monte_carlo(
    df: pd.DataFrame, P: np.ndarray, n_voltas: int, n_sim: int = 1000, seed: int = 42
):
    """Simula n_sim corridas via Cadeia de Markov e compara com os dados reais."""
    rng = np.random.default_rng(seed)
    pits_sim = np.zeros(n_sim, dtype=int)
    for k in range(n_sim):
        estado = 0  # Começa com pneu Novo
        pits = 0
        for _ in range(n_voltas):
            if estado == 3:
                pits += 1
            estado = rng.choice(len(ESTADOS), p=P[estado])
        pits_sim[k] = pits

    resumo_piloto = (
        df.groupby(["RaceId", "Driver"])
        .agg(
            voltas=("LapNumber", "max"),
            total=("TotalLaps", "max"),
            pits=("PitInTime_sec", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )
    completaram = resumo_piloto[resumo_piloto["voltas"] >= 0.9 * resumo_piloto["total"]]
    pits_reais = completaram["pits"].to_numpy()
    return pits_sim, pits_reais


def gerar_graficos(resultados: list[dict]) -> None:
    """Salva os 3 gráficos comparativos (Sakhir vs. Monza) na pasta graficos/."""
    os.makedirs("graficos", exist_ok=True)

    # 1. Matriz de transição P lado a lado
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, res in zip(axes, resultados):
        P = res["P"]
        im = ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(ESTADOS)))
        ax.set_yticks(range(len(ESTADOS)))
        ax.set_xticklabels(ESTADOS)
        ax.set_yticklabels(ESTADOS)
        ax.set_xlabel("Próximo Estado (t + 1)")
        ax.set_ylabel("Estado Atual (t)")
        ax.set_title(f"{res['circuito']} ({res['n_corridas']} corridas secas)")
        for i in range(len(ESTADOS)):
            for j in range(len(ESTADOS)):
                cor = "white" if P[i, j] > 0.5 else "black"
                ax.text(
                    j,
                    i,
                    f"{P[i, j]:.3f}",
                    ha="center",
                    va="center",
                    color=cor,
                    fontweight="bold",
                )
    fig.subplots_adjust(left=0.07, right=0.86, top=0.84, bottom=0.14, wspace=0.28)
    cax = fig.add_axes([0.89, 0.16, 0.02, 0.66])
    fig.colorbar(im, cax=cax)
    fig.suptitle("Matriz de Transição Estimada (P) — Comparação entre Pistas", fontsize=13)
    fig.savefig("graficos/matriz_transicao.png", dpi=150)
    plt.close(fig)

    # 2. Evolução das probabilidades em n passos
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    cores = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]
    for ax, res in zip(axes, resultados):
        voltas = np.arange(res["n_voltas"] + 1)
        analise = res["analise"]
        for i, estado in enumerate(ESTADOS):
            ax.plot(
                voltas,
                analise["evolucao"][:, i],
                label=f"{estado} (π={analise['pi'][i]:.3f})",
                color=cores[i],
                lw=2,
            )
            ax.axhline(analise["pi"][i], color=cores[i], linestyle="--", alpha=0.35, lw=1)
        ax.set_xlabel("Volta (n)")
        ax.set_title(f"{res['circuito']} ({res['n_voltas']} voltas)")
        ax.set_xlim(0, res["n_voltas"])
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5)
    axes[0].set_ylabel("Probabilidade")
    fig.suptitle("Evolução da Cadeia de Markov (começando com pneu Novo)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("graficos/evolucao_estados.png", dpi=150)
    plt.close(fig)

    # 3. Comparação de estratégias + validação Monte Carlo (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    cores_est = ["#4c72b0", "#dd8452", "#55a868"]
    categorias = ["0", "1", "2", "3", "4+"]
    x = np.arange(len(categorias))

    for row_idx, res in enumerate(resultados):
        ax1, ax2 = axes[row_idx]
        df_est = res["df_est"]
        deltas = df_est["Delta_vs_Real_s"]
        barras = ax1.bar(range(len(df_est)), deltas, color=cores_est, width=0.52)
        ax1.axhline(0, color="black", lw=1)
        ax1.set_xticks(range(len(df_est)))
        ax1.set_xticklabels(["Real", "Agressiva", "Conservadora"])
        ax1.set_ylabel("Diferença vs. Real (s)")
        ax1.set_title(f"{res['circuito']} — Estratégias ({res['n_voltas']} voltas)")
        ax1.grid(axis="y", alpha=0.25)
        margem = max(abs(deltas).max() * 0.45, 2.5)
        ax1.set_ylim(deltas.min() - margem, deltas.max() + margem)
        for barra, (_, row) in zip(barras, df_est.iterrows()):
            y = barra.get_height()
            offset = margem * 0.08 if y >= 0 else -margem * 0.08
            va = "bottom" if y >= 0 else "top"
            ax1.text(
                barra.get_x() + barra.get_width() / 2,
                y + offset,
                f"{y:+.1f}s\n({row['Pits_Esperados']:.2f} pits)",
                ha="center",
                va=va,
                fontsize=8.5,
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
        ax2.bar(x - 0.18, freq_real, width=0.36, label="Real (completaram >=90%)", color="#4c72b0")
        ax2.bar(x + 0.18, freq_sim, width=0.36, label="Monte Carlo (1.000 sims)", color="#dd8452")
        ax2.set_xticks(x)
        ax2.set_xticklabels(categorias)
        ax2.set_xlabel("Pit Stops na Corrida")
        ax2.set_ylabel("Frequência (%)")
        ax2.set_title(f"{res['circuito']} — Real vs. Monte Carlo")
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig("graficos/comparacao_estrategias.png", dpi=150)
    plt.close(fig)


def executar_circuito(df_all: pd.DataFrame, circuito: str, n_voltas: int) -> dict:
    """Executa toda a análise da Cadeia de Markov para uma pista."""
    df = carregar_voltas_circuito(df_all, circuito)
    n_corridas = df["RaceId"].nunique()
    df, P, contagem = estimar_matriz_transicao(df)
    analise = analisar_markov(P, n_voltas)
    c, perda_pit = estimar_tempos_por_estado(df)
    estrategias = construir_estrategias(P)
    df_est = avaliar_estrategias(estrategias, c, n_voltas)
    pits_sim, pits_reais = simular_monte_carlo(df, P, n_voltas, n_sim=1000)

    print(f"\n{'=' * 72}")
    print(f"CIRCUITO: {circuito.upper()} ({n_corridas} corridas secas, {len(df)} voltas-piloto)")
    print(f"{'=' * 72}")

    print("\n1. Contagem de Transições:")
    print(pd.DataFrame(contagem, index=ESTADOS, columns=ESTADOS))

    print("\n2. Matriz de Transição P:")
    print(pd.DataFrame(P, index=ESTADOS, columns=ESTADOS).round(4))

    print("\n3. Distribuição Estacionária (pi):")
    for estado, prob in zip(ESTADOS, analise["pi"]):
        print(f"   {estado:10s}: {prob:.4f}")
    print(f"   Pits esperados ({n_voltas} voltas, L * pi_Pit): {n_voltas * analise['pi'][3]:.2f}")

    print("\n4. Voltas Esperadas até o Próximo Pit Stop (N = (I - Q)^-1):")
    for estado, voltas in zip(ESTADOS[:3], analise["voltas_ate_pit"]):
        print(f"   Saindo de {estado:10s}: {voltas:.2f} voltas")

    print("\n5. Tempos Médios Estimados por Estado (bandeira verde):")
    for estado, tempo in zip(ESTADOS, c):
        print(f"   {estado:10s}: {tempo:.2f}s")
    print(f"   Perda líquida por pit stop: {perda_pit:.2f}s")

    print(f"\n6. Comparação de Estratégias ({n_voltas} voltas):")
    print(df_est.round(2).to_string(index=False))

    print("\n7. Monte Carlo (1.000 corridas) vs. Dados Reais:")
    print(f"   Média de pit stops (Real)       : {pits_reais.mean():.2f}")
    print(f"   Média de pit stops (Monte Carlo): {pits_sim.mean():.2f}")

    return {
        "circuito": circuito,
        "n_voltas": n_voltas,
        "n_corridas": n_corridas,
        "P": P,
        "analise": analise,
        "c": c,
        "perda_pit": perda_pit,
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
                "P(Desgastado->Pit)": r["P"][2, 3],
                "Voltas_Ate_Pit_Novo": r["analise"]["voltas_ate_pit"][0],
                "Perda_Pit_s": r["perda_pit"],
                "Pits_Real_Med": r["pits_reais"].mean(),
                "Pits_MC_Med": r["pits_sim"].mean(),
            }
            for r in resultados
        ]
    )
    print(f"\n{'=' * 72}")
    print("RESUMO COMPARATIVO ENTRE PISTAS")
    print(f"{'=' * 72}")
    print(resumo.round(3).to_string(index=False))

    gerar_graficos(resultados)
    print(
        "\nGráficos salvos em graficos/: matriz_transicao.png, "
        "evolucao_estados.png, comparacao_estrategias.png"
    )


if __name__ == "__main__":
    main()

"""
Upgrade 4: MDP Minimalista de Horizonte Finito via Equação de Bellman (Backward DP).

Estado: (t, a_t, sc_t, u_t)
  - t    em {1, ..., L}  : volta atual (não-homogeneidade natural no fim da corrida)
  - a_t  em {1, ..., L}  : idade do pneu no stint
  - sc_t em {0, 1}       : Bandeira Verde (0) vs. Safety Car / VSC (1)
  - u_t  em {0, 1}       : 1 se já cumpriu a parada obrigatória (regra FIA 2 compostos)

Ações: {0: Stay, 1: Pit}
  - Stay: custo imediato beta * (a_t - 1) se sc_t == 0 (0 se sc_t == 1), a_{t+1} = a_t + 1
  - Pit : custo imediato pit_loss_green (sc_t == 0) ou pit_loss_sc (sc_t == 1) + desgaste da volta,
          reinicia a_{t+1} = 1 e força u_{t+1} = 1.

Compara Política Ótima Estocástica (P_SC calibrado nas 173 corridas) contra:
  - MDP Determinístico (P_SC = 0)
  - Política Real Empírica h(a) (de markov_pitstop.py)
  - Heurística Fixa Subótima (1 parada em Sakhir / 2 paradas em Monza)

Gera graficos/politica_otima_mdp.png.

Uso:
    python src/solve_simple_mdp.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import markov_pitstop as mp  # noqa: E402
from src.analise_teorica import analisar_safety_car_173_corridas  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
GRAFICOS_DIR = PROJECT_ROOT / "graficos"

FIA_PENALIDADE = 10_000.0
PIT_LOSS_SC_LIMPO = 13.0   # Perda líquida típica sob SC/VSC (~10-14s, sem fila de agrupamento)
PIT_LOSS_SC_CONS = 16.6    # Mediana conservadora bruta nas 173 corridas (inclui agrupamento)


def solve_bellman_mdp(
    total_laps: int,
    deg_beta: float,
    pit_loss_green: float,
    pit_loss_sc: float,
    P_sc: np.ndarray,
    deterministic: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve o MDP de horizonte finito L por Indução Retroativa (Equação de Bellman).
    Retorna V_1 (a, sc, u) e a matriz de política ótima pol[t, a, sc, u] in {0: Stay, 1: Pit}.
    """
    L = int(total_laps)
    V = np.zeros((L + 2, 2, 2), dtype=float)
    V[:, :, 0] = FIA_PENALIDADE  # Penalidade terminal se terminar sem parar (u_{L+1} = 0)
    pol = np.zeros((L + 1, L + 1, 2, 2), dtype=np.int8)

    Pt = np.array([[1.0, 0.0], [1.0, 0.0]]) if deterministic else P_sc
    psc_eff = pit_loss_green if deterministic else pit_loss_sc

    for t in range(L, 0, -1):
        V_next = np.zeros_like(V)
        for a in range(1, t + 1):
            for sc in (0, 1):
                for u in (0, 1):
                    lap_pen = deg_beta * (a - 1) if sc == 0 else 0.0
                    ev_stay = Pt[sc, 0] * V[min(a + 1, L), 0, u] + Pt[sc, 1] * V[min(a + 1, L), 1, u]
                    q_stay = lap_pen + ev_stay

                    if t == L:
                        V_next[a, sc, u] = q_stay
                        pol[t, a, sc, u] = 0
                    else:
                        pit_cost = pit_loss_green if sc == 0 else psc_eff
                        ev_pit = Pt[sc, 0] * V[1, 0, 1] + Pt[sc, 1] * V[1, 1, 1]
                        q_pit = lap_pen + pit_cost + ev_pit
                        if q_pit < q_stay:
                            V_next[a, sc, u] = q_pit
                            pol[t, a, sc, u] = 1
                        else:
                            V_next[a, sc, u] = q_stay
                            pol[t, a, sc, u] = 0
        V = V_next
    return V, pol


def extrair_trajetoria_verde(pol: np.ndarray, total_laps: int) -> list[int]:
    """Simula a sequência de voltas de pit stop sob cenário 100% Bandeira Verde."""
    a, u = 1, 0
    pits: list[int] = []
    for t in range(1, total_laps + 1):
        if pol[t, a, 0, u] == 1:
            pits.append(t)
            a, u = 1, 1
        else:
            a += 1
    return pits


def simular_monte_carlo_politicas(
    total_laps: int,
    deg_beta: float,
    pit_loss_green: float,
    pit_loss_sc: float,
    h_real: np.ndarray,
    P_sc: np.ndarray,
    pol_stoch: np.ndarray,
    pol_det: np.ndarray,
    naive_pits: list[int],
    n_sim: int = 10_000,
    seed: int = 42,
) -> dict:
    """Compara 4 estratégias sobre 10.000 corridas simuladas com Safety Car estocástico."""
    rng = np.random.default_rng(seed)
    L = int(total_laps)
    A_h = len(h_real)
    naive_set = set(naive_pits)

    c_stoch = np.zeros(n_sim)
    c_det = np.zeros(n_sim)
    c_real = np.zeros(n_sim)
    c_naive = np.zeros(n_sim)
    pits_stoch = np.zeros(n_sim, dtype=int)
    pits_real = np.zeros(n_sim, dtype=int)
    has_sc = np.zeros(n_sim, dtype=bool)
    real_violated = np.zeros(n_sim, dtype=bool)

    for k in range(n_sim):
        seq = np.zeros(L, dtype=int)
        sc = 0
        for t in range(L):
            seq[t] = sc
            sc = int(rng.choice(2, p=P_sc[sc]))
        has_sc[k] = bool((seq > 0).any())

        # 1. MDP Estocástico
        cost, a, u, n_p = 0.0, 1, 0, 0
        for t in range(1, L + 1):
            s = seq[t - 1]
            lp = deg_beta * (a - 1) if s == 0 else 0.0
            if pol_stoch[t, a, s, u] == 1:
                cost += lp + (pit_loss_green if s == 0 else pit_loss_sc)
                a, u, n_p = 1, 1, n_p + 1
            else:
                cost += lp
                a += 1
        if u == 0:
            cost += FIA_PENALIDADE
        c_stoch[k] = cost
        pits_stoch[k] = n_p

        # 2. MDP Determinístico (ignora sc_t -> consulta sempre coluna sc=0)
        cost, a, u = 0.0, 1, 0
        for t in range(1, L + 1):
            s = seq[t - 1]
            lp = deg_beta * (a - 1) if s == 0 else 0.0
            if pol_det[t, a, 0, u] == 1:
                cost += lp + (pit_loss_green if s == 0 else pit_loss_sc)
                a, u = 1, 1
            else:
                cost += lp
                a += 1
        if u == 0:
            cost += FIA_PENALIDADE
        c_det[k] = cost

        # 3. Política Real Empírica h(a) (mesma regra de janela fim de corrida do markov_pitstop.py)
        cost, a, u, n_p = 0.0, 1, 0, 0
        for t in range(1, L + 1):
            s = seq[t - 1]
            lp = deg_beta * (a - 1) if s == 0 else 0.0
            ht = 0.0 if t > L - mp.JANELA_FIM_CORRIDA else h_real[min(a - 1, A_h - 1)]
            if rng.random() < ht:
                cost += lp + (pit_loss_green if s == 0 else pit_loss_sc)
                a, u, n_p = 1, 1, n_p + 1
            else:
                cost += lp
                a += 1
        real_violated[k] = u == 0
        c_real[k] = cost
        pits_real[k] = n_p

        # 4. Heurística Fixa Subótima
        cost, a, u = 0.0, 1, 0
        for t in range(1, L + 1):
            s = seq[t - 1]
            lp = deg_beta * (a - 1) if s == 0 else 0.0
            if t in naive_set:
                cost += lp + (pit_loss_green if s == 0 else pit_loss_sc)
                a, u = 1, 1
            else:
                cost += lp
                a += 1
        if u == 0:
            cost += FIA_PENALIDADE
        c_naive[k] = cost

    real_comp = c_real[~real_violated]
    return {
        "c_stoch": c_stoch,
        "c_det": c_det,
        "c_real_comp": real_comp,
        "c_naive": c_naive,
        "pits_stoch": pits_stoch,
        "pits_real": pits_real,
        "has_sc": has_sc,
        "pct_real_violated": float(real_violated.mean() * 100.0),
    }


def _build_regime_grid(pol: np.ndarray, L: int, u_val: int) -> np.ndarray:
    """
    Codifica mapa 2D (idade x volta):
      0 = Manter na pista (STAY em Verde e em SC)
      1 = Janela Oportunística de Safety Car (STAY em Verde, PIT se SC)
      2 = Pit Obrigatório (PIT em Verde e em SC)
      NaN = estado inatingível (idade > volta atual)
    """
    grid = np.full((L, L), np.nan, dtype=float)
    for t in range(1, L + 1):
        for a in range(1, t + 1):
            act_g = int(pol[t, a, 0, u_val])
            act_sc = int(pol[t, a, 1, u_val])
            if act_g == 1:
                grid[a - 1, t - 1] = 2.0
            elif act_sc == 1:
                grid[a - 1, t - 1] = 1.0
            else:
                grid[a - 1, t - 1] = 0.0
    return grid


def _green_boundary_curve(pol: np.ndarray, L: int, u_val: int) -> tuple[np.ndarray, np.ndarray]:
    """Extrai a idade mínima a*(t) que dispara Pit em Bandeira Verde."""
    ts, ages = [], []
    for t in range(1, L + 1):
        pit_ages = [a for a in range(1, t + 1) if pol[t, a, 0, u_val] == 1]
        if pit_ages:
            ts.append(t)
            ages.append(min(pit_ages))
    return np.array(ts), np.array(ages)


def _trace_ages(L: int, pit_laps: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Trajetória (volta, idade) para plotagem sobre o mapa de decisão."""
    ts = np.arange(1, L + 1)
    ages = np.zeros(L, dtype=int)
    a = 1
    pset = set(pit_laps)
    for idx, t in enumerate(ts):
        ages[idx] = a
        a = 1 if t in pset else a + 1
    return ts, ages


def plotar_politica_otima(res_list: list[dict]) -> None:
    """Salva graficos/politica_otima_mdp.png (2x2: mapas de decisão + benchmark Monte Carlo)."""
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    cmap = ListedColormap(["#edf2f7", "#f4a261", "#d62728"])
    cmap.set_bad(color="#fafafa")

    sakhir = res_list[0]
    monza = res_list[1]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6))
    paineis = [
        (axes[0, 0], sakhir, 0, "Sakhir (57v) — 1ª Parada (u=0)"),
        (axes[0, 1], sakhir, 1, "Sakhir (57v) — Após 1ª Parada (u=1)"),
        (axes[1, 0], monza, 0, "Monza (53v) — 1ª Parada (u=0; para u=1 é 100% Manter)"),
    ]

    for ax, res, u_val, titulo in paineis:
        L = res["L"]
        grid = _build_regime_grid(res["pol_stoch"], L, u_val)
        ax.imshow(
            grid,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=2,
            extent=[0.5, L + 0.5, 0.5, L + 0.5],
            interpolation="nearest",
        )
        # Fronteira determinística em Bandeira Verde (tracejada azul)
        td, ad = _green_boundary_curve(res["pol_det"], L, u_val)
        if len(td) > 0:
            ax.plot(td, ad, color="#1d3557", ls="--", lw=1.8, label="Fronteira Determinística (P_SC=0)")

        # Trajetória ótima em 100% Verde
        ts_g, ag_g = _trace_ages(L, res["pits_green_stoch"])
        ax.plot(ts_g, ag_g, color="#006d77", lw=2.0, label=f"Trajetória 100% Verde ({res['pits_green_stoch']})")

        if u_val == 1 and res["circuito"] == "Sakhir":
            ax.axvspan(52.5, L + 0.5, color="#264653", alpha=0.14)
            ax.text(54.8, 43, "Zona\nSem Pit\n(t≥53)", fontsize=7.8, ha="center", color="#1d3557", fontweight="bold")

        ax.set_title(titulo, fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Volta da Corrida (t)")
        ax.set_ylabel("Idade do Pneu (a_t)")
        ax.set_xlim(1, L)
        ax.set_ylim(1, min(L, 45) if res["circuito"] == "Sakhir" and u_val == 0 else L)
        ax.grid(alpha=0.2, linestyle=":")
        ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # Painel 4 (inferior direito): Benchmark Monte Carlo (10.000 simulações)
    ax_mc = axes[1, 1]
    labels = ["MDP\nEstocástico", "MDP\nDeterminístico", "Política Real\nEmpírica h(a)", "Heurística Fixa\nSubótima*"]
    x = np.arange(len(labels))
    w = 0.35

    s_vals = [
        sakhir["mc"]["c_stoch"].mean(),
        sakhir["mc"]["c_det"].mean(),
        sakhir["mc"]["c_real_comp"].mean(),
        sakhir["mc"]["c_naive"].mean(),
    ]
    m_vals = [
        monza["mc"]["c_stoch"].mean(),
        monza["mc"]["c_det"].mean(),
        monza["mc"]["c_real_comp"].mean(),
        monza["mc"]["c_naive"].mean(),
    ]

    b1 = ax_mc.bar(x - w / 2, s_vals, width=w, color="#1f77b4", label="Sakhir (57v; *Fixa 1 parada v.29)")
    b2 = ax_mc.bar(x + w / 2, m_vals, width=w, color="#d62728", label="Monza (53v; *Fixa 2 paradas v.18,36)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_mc.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.1f}s",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax_mc.set_xticks(x)
    ax_mc.set_xticklabels(labels, fontsize=8.8)
    ax_mc.set_ylabel("Tempo Extra Esperado (Degradação + Pits, s)")
    ax_mc.set_title("Validação Monte Carlo (10.000 corridas com SC estocástico)", fontsize=10.8, fontweight="bold")
    ax_mc.set_ylim(0, max(max(s_vals), max(m_vals)) * 1.18)
    ax_mc.grid(axis="y", alpha=0.25)
    ax_mc.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    legend_handles = [
        Patch(facecolor="#edf2f7", edgecolor="gray", label="Manter na pista (STAY)"),
        Patch(facecolor="#f4a261", edgecolor="gray", label="Janela Oportunística de Safety Car (PIT só se SC=1)"),
        Patch(facecolor="#d62728", edgecolor="gray", label="Pit Obrigatório (PIT mesmo em Bandeira Verde)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "MDP Minimalista de Bellman: Política Ótima sob Risco de Safety Car (P_SC calibrado em 173 corridas)",
        fontsize=12.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.055, 1, 0.945])
    out_path = GRAFICOS_DIR / "politica_otima_mdp.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    df_all = pd.read_parquet(DATA_DIR / "driver_laps_2018_2025.parquet")
    sc_info = analisar_safety_car_173_corridas()
    P_sc = sc_info["P"]

    print("=" * 82)
    print("UPGRADE 4: MDP MINIMALISTA DE BELLMAN (HORIZONTE FINITO + SAFETY CAR)")
    print("=" * 82)
    print(f"P_SC (173 corridas): P(SC|Verde)={P_sc[0,1]:.4f}, P(SC|SC)={P_sc[1,1]:.4f} | Pit SC limpo={PIT_LOSS_SC_LIMPO:.1f}s")

    resultados = []
    naive_cfg = {"Sakhir": [29], "Monza": [18, 36]}

    for circ, L in mp.CIRCUITOS:
        df = mp.carregar_voltas_circuito(df_all, circ)
        _, h_real, _ = mp.estimar_cadeia_renovacao(df)
        deg, pit_g, _ = mp.estimar_custos(df)

        V_s, pol_s = solve_bellman_mdp(L, deg, pit_g, PIT_LOSS_SC_LIMPO, P_sc, deterministic=False)
        V_d, pol_d = solve_bellman_mdp(L, deg, pit_g, PIT_LOSS_SC_LIMPO, P_sc, deterministic=True)

        pits_g_s = extrair_trajetoria_verde(pol_s, L)
        pits_g_d = extrair_trajetoria_verde(pol_d, L)
        mc = simular_monte_carlo_politicas(
            L, deg, pit_g, PIT_LOSS_SC_LIMPO, h_real, P_sc, pol_s, pol_d, naive_cfg[circ]
        )

        # Sensibilidade rápida ao custo conservador de SC (16.6s)
        V_cons, pol_cons = solve_bellman_mdp(L, deg, pit_g, PIT_LOSS_SC_CONS, P_sc, deterministic=False)
        mc_cons = simular_monte_carlo_politicas(
            L, deg, pit_g, PIT_LOSS_SC_CONS, h_real, P_sc, pol_cons, pol_d, naive_cfg[circ]
        )

        vss_all = mc["c_det"] - mc["c_stoch"]
        vss_sc = vss_all[mc["has_sc"]]
        gain_real = mc["c_real_comp"].mean() - mc["c_stoch"].mean()
        gain_naive = mc["c_naive"].mean() - mc["c_stoch"].mean()

        # Início da janela oportunística SC (u=0) vs Verde
        sc_win_start = next((t for t in range(1, L + 1) if any(pol_s[t, a, 1, 0] == 1 for a in range(1, t + 1))), None)
        gr_win_start = next((t for t in range(1, L + 1) if any(pol_s[t, a, 0, 0] == 1 for a in range(1, t + 1))), None)

        print(f"\n--- {circ} (L={L}v, beta={deg:.4f} s/v, pit_Verde={pit_g:.2f}s, pit_SC={PIT_LOSS_SC_LIMPO:.1f}s) ---")
        print(f"  100% Verde: MDP Determinístico={pits_g_d} | MDP Estocástico={pits_g_s}")
        print(f"  1ª Parada (u=0): Janela SC abre na volta {sc_win_start} vs Verde na volta {gr_win_start}")
        print(f"  Valor esperado Bellman V_1(a=1, Verde, u=0) = {V_s[1, 0, 0]:.2f}s (vs Det planejado {V_d[1, 0, 0]:.2f}s)")
        print(
            f"  MC (10.000 sims): Estocástico={mc['c_stoch'].mean():.2f}s ({mc['pits_stoch'].mean():.2f} pits) | "
            f"Det={mc['c_det'].mean():.2f}s | Real={mc['c_real_comp'].mean():.2f}s ({mc['pits_real'].mean():.2f} pits, "
            f"{mc['pct_real_violated']:.1f}% 0-pit) | Fixa={mc['c_naive'].mean():.2f}s"
        )
        print(
            f"  Economia Estocástico vs Det: geral=+{vss_all.mean():.2f}s | em corridas c/ SC ({mc['has_sc'].mean()*100:.1f}%)=+{vss_sc.mean():.2f}s"
        )
        print(f"  Economia Estocástico vs Real=+{gain_real:.2f}s | vs Fixa=+{gain_naive:.2f}s")
        print(
            f"  [Sensibilidade Pit_SC={PIT_LOSS_SC_CONS:.1f}s]: V_1={V_cons[1,0,0]:.2f}s | "
            f"Ganho vs Det: geral=+{(mc_cons['c_det']-mc_cons['c_stoch']).mean():.2f}s, "
            f"c/ SC=+{(mc_cons['c_det']-mc_cons['c_stoch'])[mc_cons['has_sc']].mean():.2f}s"
        )

        resultados.append(
            {
                "circuito": circ,
                "L": L,
                "deg": deg,
                "pit_green": pit_g,
                "pol_stoch": pol_s,
                "pol_det": pol_d,
                "pits_green_stoch": pits_g_s,
                "pits_green_det": pits_g_d,
                "mc": mc,
            }
        )

    plotar_politica_otima(resultados)
    print(f"\nGráfico salvo em: {GRAFICOS_DIR / 'politica_otima_mdp.png'}")


if __name__ == "__main__":
    main()

# Estratégias de Pit Stop — Processos Estocásticos

Este projeto aplica conceitos de Processos Estocásticos para modelar e analisar estratégias de paradas de pit stop na Fórmula 1. A partir de dados reais de corridas obtidos pela biblioteca `fastf1`, investigamos decisões de troca de pneus sob incerteza (degradação, tráfego e eventos de pista).

## Como baixar os dados

1. Instale a biblioteca (Python 3.9+):

```bash
pip install fastf1
```

2. Carregue uma corrida em Python (o cache local evita baixar os mesmos dados novamente):

```python
import os
import fastf1

os.makedirs("cache", exist_ok=True)
fastf1.Cache.enable_cache("cache")

session = fastf1.get_session(2024, "Bahrain", "R")  # ano, GP, sessão ('R' = corrida)
session.load()

laps = session.laps
print(laps[["Driver", "LapNumber", "LapTime", "Compound", "TyreLife", "Stint", "PitInTime"]].head())
```

## O que tem nos dados

- **Voltas (`session.laps`)**: tabela volta a volta por piloto com tempos de volta e setores (`LapTime`, `Sector1Time`–`Sector3Time`), posição (`Position`) e status de pista (`TrackStatus`, incluindo bandeira amarela, VSC e Safety Car).
- **Pneus e Pit Stops (em `session.laps`)**: composto utilizado (`Compound`), idade do pneu em voltas (`TyreLife`), número do stint (`Stint`) e horários de entrada e saída dos boxes (`PitInTime`, `PitOutTime`).
- **Clima (`session.weather_data`)**: temperatura do ar e da pista, umidade, vento e ocorrência de chuva ao longo da corrida.
- **Eventos de corrida (`session.race_control_messages`)**: mensagens oficiais da direção de prova (Safety Car, bandeiras, incidentes e punições).
- **Telemetria (`lap.get_telemetry()`)**: séries de alta frequência por volta com velocidade, aceleração, freio, marcha e DRS (opcional para análises mais detalhadas).

## Como rodar o modelo

O modelo lê diretamente a base local tratada em `data/driver_laps_2018_2025.parquet` (gerada por `src/ingest_and_clean.py`), sem precisar baixar os dados da API novamente.

1. Instale as dependências:

```bash
py -m pip install --user -r requirements.txt
```

2. Execute o script da Cadeia de Markov:

```bash
py markov_pitstop.py
```

O script modela uma **Cadeia de Markov de Renovação por idade do pneu (`StintLap`)** comparando duas pistas contrastantes (**Sakhir/Bahrein** vs. **Monza/Itália**, corridas secas de 2018–2025). Ele exibe no terminal a taxa de parada $h(a)$, a distribuição estacionária $\pi$, as voltas esperadas até o próximo pit stop ($N = (I - Q)^{-1}$), a comparação de estratégias (com degradação intra-stint contínua) e a simulação de Monte Carlo, além de salvar 3 gráficos em `graficos/` (`hazard_e_voltas_ate_pit.png`, `evolucao_estados.png` e `comparacao_estrategias.png`).

A apresentação em Beamer/LaTeX do projeto está em `apresentacao/apresentacao.tex` (e compilada em `apresentacao/apresentacao.pdf`).

### Estimação dos parâmetros do MDP

```bash
py src/estimate_mdp_params.py
```

Lê `data/driver_laps_2018_2025.parquet`, `data/race_level_laps_2018_2025.csv` e `data/races_metadata.csv` (não precisa de `fastf1` nem de internet) e imprime: (1) a cadeia de Markov de Safety Car/VSC com testes de ordem e homogeneidade, (2) a perda de tempo no pit stop em bandeira verde vs. SC/VSC, (3) a degradação do pneu por composto (com efeitos fixos por stint) e (4) um relatório de anomalias dos dados.

### Solver do MDP e Validação Out-of-Sample (2018–2023 → 2024–2025)

```bash
py src/mdp_pitstop.py
```

Estima todos os parâmetros estritamente no conjunto de treino (**2018–2023**): cadeia de Markov de 3 estados (`Verde`, `VSC`, `SC Físico`), perda líquida no pit stop por regime/circuito e modelo de ritmo + degradação por composto via **Efeitos Fixos Bidirecionais** (`Corrida-Piloto` + `Corrida-Volta`). Resolve o **MDP de horizonte finito** por Indução Retroativa (incluindo a regra da FIA de uso de ≥ 2 compostos secos), avalia a política ótima *out-of-sample* nas **38 corridas secas de 2024–2025** contra baselines (Estratégia Real, Fixa 1 Parada, Fixa 2 Paradas e MDP Determinístico) e salva:
- `data/mdp_backtest_2024_2025.csv`
- `graficos/mdp_politica_otima.png`
- `graficos/mdp_backtest_2024_2025.png`
- `graficos/mdp_estudo_caso_e_mc.png`

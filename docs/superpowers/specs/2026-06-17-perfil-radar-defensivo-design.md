# Perfil defensivo via radar de percentis — Design

Data: 2026-06-17
Branch: dei-v2

## Objetivo

Transformar as métricas DEI em **perfis de jogador** legíveis: para cada defensor,
um radar de percentis que mostra *que tipo de defensor* ele é (não só "quão bom").
Atende ao objetivo inicial do projeto ("definir perfis de jogadores") e serve para
ilustrar casos (ex.: Huijsen, alto em supressão e cobertura no evento).

## Decisões e justificativa (baseadas nos dados)

Análise feita sobre `data/processed/dei_v2_season.parquet` (377 jogos, 550 jogadores),
jogadores de linha com `jogos > 13` (n=346).

### 1. As métricas DEI colapsam em ~2 dimensões reais

Spearman entre as variantes `_per_sec` revelou forte redundância:

| Par | ρ |
|---|---|
| dei_zone ↔ dei_pc_only | +0.96 |
| dei_credit ↔ dei_debit | +0.96 |
| dei_cont ↔ dei_pc_only | −0.91 |
| dei_supr_g2 ↔ dei_full_top | +0.91 |
| dei_cont ↔ dei_debit | −0.92 |
| dei_full_top ↔ dei_disc_v2 | +0.85 |
| **dei_cont ↔ dei_disc_v2** | **−0.01** (independentes) |

Conclusão: quase toda a família de fluxo (`cont`, `credit`, `debit`, `zone`,
`pc_only`, `supr_g2`, `full_top`) mede uma única dimensão — "controle/supressão de
ameaça por volume". A única faceta genuinamente distinta é `dei_disc_v2` (cobertura
no momento do evento). `dei_supr_g2` fica no meio (ρ ≈ 0.5–0.7 com as duas pontas).

Isto **descartou** a decomposição credit/debit (eram ρ=0.96, não facetas distintas)
e qualquer radar de 4+ eixos com essas métricas (todo 4º candidato correlaciona
>0.85 com `cont` ou `supr_g2`).

### 2. Eixos do radar — 3, curados e não-redundantes

Todos em `_per_sec`, todos "maior = melhor" (sem inversão):

1. `dei_cont` — controle de fluxo de ameaça (líquido)
2. `dei_supr_g2` — supressão contrafactual (xt²)
3. `dei_disc_v2` — cobertura no momento do evento

Maior par de correlação dentro do conjunto: `supr_g2 ↔ disc_v2` = 0.69 (aceitável);
`cont ↔ disc_v2` = −0.01 (ortogonais). Nenhum par > 0.85.

### 3. Normalização — percentil dentro da família posicional

As métricas são fortemente confundidas com a posição (ex.: mediana de
`dei_supr_g2_per_sec` FB=0.097 vs CM=0.028). Percentil **global** só recodificaria
a posição. Portanto: percentil 0–100 por **ranking dentro da família**, para que o
perfil signifique "alto/baixo *para a posição dele*".

Famílias (grupos pequenos fundidos para estabilidade do percentil):

| Família | pos_group | n (jogos>13) |
|---|---|---|
| CB | CB | 66 |
| FB | FB | 60 |
| Meio | DM + CM + AM | 107 |
| Ataque | W + CF | 113 |

GK fica fora. População de referência: jogadores de linha com `jogos > 13` (346).

## Componentes

- **`src/perfil_radar_v2.py`** (novo). Não altera o runner nem artefatos existentes.
  - Lê `data/processed/dei_v2_season.parquet`.
  - Calcula percentil por família para os 3 eixos (`rank(pct=True)*100`).
  - Grava `results/dei_percentis.parquet` (+ `.csv`): `player_id, name, pos,
    pos_group, familia, jogos, n_soas`, os 3 valores brutos `_per_sec` e os 3 percentis.
  - `plot_radar(jogador)`: gráfico polar de 3 eixos (0–100), rótulos com o percentil.
  - `main`: gera figuras-exemplo (Huijsen + 2–3 contrastes) em `results/figures_v2/`.

## Validações

- Confirmar que os 3 eixos passam no split-half (fig4, limiar ρ=0.70) antes de virar
  perfil; anotar ρ de cada um.
- Direção unificada ("maior = melhor"); `dei_xt_only` (ameaça enfrentada = exposição,
  não skill) **não** entra como eixo.
- Documentar abertamente o achado das ~2 dimensões (justifica os 3 eixos curados).

## Fora de escopo (roadmap futuro)

- Engenheirar dimensões realmente novas (DEI por terço do campo / por fase de jogo /
  proatividade) para um radar 4–6 eixos genuíno.
- Clustering em arquétipos nomeados.
- Split-half **por time, dividindo jogos** (o atual fig4 divide jogadas por jogador) —
  validaria DEI como assinatura coletiva, complementando as figs 5/6.

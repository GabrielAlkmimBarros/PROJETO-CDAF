# Projeto Consolidado — DEI: Defensive Effectiveness Index

## Quantificando Efetividade Defensiva Individual via Fusão de Expected Threat e Pitch Control

> **Disciplina:** Ciência de Dados Aplicada ao Futebol — UFMG
> **Tipo de trabalho:** Artigo científico (projeto de disciplina)
> **Grupo:** 5 pessoas
> **Prazo:** Entrega em junho (~8 semanas de execução)
> **Liga foco:** Premier League (4 temporadas de tracking PFF + eventos Gradient v2.6)
> **Biblioteca principal:** Gandula (SALab/UFMG)

---

## Sumário

1. [Resumo Executivo](#1-resumo-executivo)
2. [Pergunta de Pesquisa e Hipóteses](#2-pergunta-de-pesquisa-e-hipóteses)
3. [Revisão da Literatura — Os 6 Artigos Baseline + OBSO](#3-revisão-da-literatura)
4. [Gap Identificado e Diferencial Científico](#4-gap-identificado-e-diferencial-científico)
5. [Modelagem Detalhada do DEI](#5-modelagem-detalhada-do-dei)
6. [Metodologia de Implementação](#6-metodologia-de-implementação)
7. [Estratégia de Validação](#7-estratégia-de-validação)
8. [Plano de Execução para 8 Semanas × 5 Pessoas](#8-plano-de-execução)
9. [Estrutura do Artigo Final](#9-estrutura-do-artigo-final)
10. [Riscos, Pendências e Mitigações](#10-riscos-pendências-e-mitigações)
11. [Glossário e Notação](#11-glossário-e-notação)

---

## 1. Resumo Executivo

Propomos uma nova métrica — o **DEI (Defensive Effectiveness Index)** — para quantificar a efetividade defensiva individual no futebol. A métrica combina duas abordagens estabelecidas que, até onde sabemos, nunca foram fundidas para esse fim específico na literatura:

- **Expected Threat (xT)** do adversário, calculado via cadeia de Markov sobre dados de evento
- **Pitch Control (PC)** do defensor, calculado frame a frame sobre dados de tracking e decomposto por jogador

A ideia central é que um defensor eficaz não é apenas aquele que faz tackles e interceptações, mas aquele que **suprime ameaça ofensiva** ao controlar espaços valiosos — mesmo sem tocar na bola. A métrica é, portanto, uma métrica **off-ball** que complementa (sem substituir) as métricas tradicionais.

Para validar a contribuição, comparamos o DEI com:

1. Métricas tradicionais (tackles, interceptações por 90min)
2. Componentes isolados (apenas xT, apenas PC)
3. **OBSO** (Off-Ball Scoring Opportunity, Spearman 2018) — baseline central, dado que foi estendido pelo SALab/UFMG (Rios-Neto et al. 2020)

O trabalho é **descritivo**, não preditivo nem classificatório. Não treinamos modelos de ML — usamos modelos analíticos bem estabelecidos (Markov para xT, físico para PC) e propomos uma **fórmula de fusão original**. A contribuição científica está na combinação, na segmentação em SOAs (Sequências Ofensivas Ameaçadoras), e na atribuição individual via decomposição do PC.

---

## 2. Pergunta de Pesquisa e Hipóteses

### Pergunta de Pesquisa

> **Como quantificar a efetividade defensiva individual no futebol, avaliando a capacidade de cada defensor em suprimir o valor ofensivo (xT) do adversário por meio do controle espacial (pitch control)?**

### Hipóteses

| # | Hipótese | Como será testada |
|---|----------|-------------------|
| **H1** | Defensores mais eficazes mantêm alto pitch control nas zonas de alto xT, reduzindo as oportunidades ofensivas do adversário | Análise de heatmaps de DEI sobrepostos a heatmaps de xT |
| **H2** | O DEI correlaciona-se com indicadores tradicionais de qualidade defensiva (gols sofridos no nível do time, valor de mercado no nível do jogador) | Correlação de Pearson/Spearman |
| **H3** | A fusão xT × PC supera cada componente isolado | Ablação: DEI vs xT-only vs PC-only |
| **H4** | O DEI captura contribuições off-ball que métricas tradicionais (tackles, interceptações) não registram | Jogadores com alto DEI e baixo volume de ações defensivas |
| **H5** | O DEI baseado em xT difere significativamente de uma versão baseada em OBSO, especialmente para defensores que atuam longe da área | Comparação de rankings top-20 entre DEI-xT e DEI-OBSO |

---

## 3. Revisão da Literatura

### 3.1 Os 6 Artigos Baseline

#### 3.1.1 VAEP — *Actions Speak Louder than Goals* (Decroos et al., 2019)

**Ideia central.** Valora toda ação on-ball como a diferença entre `P(score)` e `P(concede)` na janela das próximas ações, treinando CatBoost sobre dados de evento (Wyscout).

**Valor para nós.** Estabelece o paradigma de "valorar ação via mudança de probabilidade". O VAEP decompõe valor em componente ofensivo e defensivo, mas o componente defensivo é calculado apenas para ações on-ball (ex: tackle). Os próprios autores citam **posicionamento off-ball** como limitação central.

**Por que não resolve nosso problema.** Só avalia ações on-ball. Um zagueiro que evita ataques por posicionamento nunca "aparece" no VAEP defensivo.

---

#### 3.1.2 Player Chemistry (Bransen & Van Haaren, 2020)

**Ideia central.** Quantifica a "química" entre pares de jogadores — ofensiva (quando se beneficiam mutuamente em jogadas de ataque) e defensiva (quando se complementam em recuperações).

**Valor para nós.** Introduz a noção de **Joint Defensive Impact (JDI)**, que compara o desempenho ofensivo do adversário quando um defensor está em campo vs quando não está.

**Por que não resolve nosso problema.** Foco em pares, não em indivíduo. Usa apenas dados de evento. Resolução grosseira (jogo-a-jogo, não frame-a-frame).

---

#### 3.1.3 EPV — *Expected Possession Value Framework* (Fernández, Bornn, Cervone, 2020)

**Ideia central.** Decompõe o EPV (valor esperado da posse) em superfícies espaciais contínuas usando CNNs (SoccerMap) treinadas sobre tracking. Cada ponto do campo tem um valor que reflete "quanto o time atacante lucraria se a bola parasse aqui".

**Valor para nós.** Fundamenta o uso de **superfícies espaciais** como representação. Introduz conceitos diretamente reaproveitáveis — *Pitch Influence*, *Pitch Control*, *Dynamic Pressure Lines*.

**Por que não resolve nosso problema.** O foco é vantagem ofensiva off-ball ("onde o atacante cria valor ao se mover"). O DEI é o inverso dialético: "onde o defensor suprime valor ao se mover". Mas o ferramental é compatível.

---

#### 3.1.4 DAxT — *What Happened Next?* (Merhej et al., 2021)

**Ideia central.** Treina MLP para prever o xT do próximo evento dada uma sequência de ações anteriores. Quando ocorre uma tackle/interceptação, a previsão do modelo vira o "valor" daquela ação defensiva — o xT que ela **impediu**.

**Valor para nós.** O artigo mais próximo da nossa proposta. Usa xT como base e foca em defesa. Correlação com valor de mercado: r = 0.533.

**Por que não resolve nosso problema.** Só considera ações on-ball (tackles e interceptações). **Os próprios autores sugerem, em trabalho futuro, usar tracking data e pitch control.** É justamente o que fazemos.

---

#### 3.1.5 DEFCON — *Better Prevent than Tackle* (Kim et al., 2025)

**Ideia central.** Usa Graph Attention Networks para estimar, a cada estado de jogo, a probabilidade de sucesso e o valor esperado de cada opção ofensiva (passe para cada companheiro, drible, chute). O crédito defensivo de cada jogador é proporcional à sua **probabilidade de receber a bola caso a ação falhasse**.

**Fórmula central (de responsabilidade):**

Para uma ação `a` no estado `s_k`, a responsabilidade do defensor `v` é:

```
w_v(s_k, a) = P(R_k = v | s_k, a, O_k = 0)
```

Onde `R_k` é a identidade de quem recebe a bola e `O_k = 0` indica falha da ação. Em palavras: "se a ação falhasse, qual a probabilidade de que o defensor v ficasse com a bola?"

**Valor para nós.** É o concorrente direto mais sofisticado. Funciona com tracking + evento. Atribui crédito individualmente e contempla cenários off-ball via `receiver probability`.

**Por que não resolve nosso problema (nossa diferenciação).**

- **Complexidade:** requer treinar múltiplas GNNs; caixa-preta; difícil reproduzir.
- **Interpretabilidade:** a atribuição via probabilidade condicional é menos legível que via "quem controla espaço ao redor da zona ameaçada".
- **Dependência de ML pesado:** o DEI é analítico, sem treinamento de rede.

**Ponto de atenção crítico.** A fórmula de responsabilidade do DEFCON é **conceitualmente mais defensável** do que a nossa versão inicial (`PC_j / Σ PC`). Discutiremos isso na Seção 5.

---

#### 3.1.6 CDHMM — *Off Ball Defensive Role and Performance* (Groom et al., 2026)

**Ideia central.** Usa um Covariate-Dependent Hidden Markov Model para inferir, em escanteios, se cada defensor está em modo man-marking ou zonal marking, sem labels. Usa os roles inferidos para atribuir crédito defensivo contextualizado.

**Valor para nós.** Três contribuições relevantes:

1. **Atribuição por role** em vez de atribuição uniforme.
2. **Role-conditioned ghosting:** gera posições contrafactuais para comparar "o que o defensor fez" vs "o que um defensor médio naquele role faria".
3. **Sugere explicitamente usar xT como output metric em open play** — ou seja, o nosso projeto é um trabalho futuro que o próprio CDHMM aponta.

**Por que não resolve nosso problema.** Limitado a set-pieces (escanteios). Não faz fusão xT × PC no open play.

---

### 3.2 OBSO — O Baseline Crítico Adicional

#### 3.2.1 O modelo original (Spearman, 2018)

O **Off-Ball Scoring Opportunity** é uma superfície contínua sobre o campo que responde: *"qual a probabilidade de um atacante off-ball marcar o próximo gol a partir do ponto r?"*.

**Fórmula:**

```
OBSO(r) = P(S_r | D) × P(C_r | D) × P(T_r | D)
```

Onde `D` é o estado instantâneo do jogo e:
- `P(S_r | D)` = probabilidade de marcar gol a partir do ponto r (Score Model — tipicamente função monotônica decrescente da distância ao gol)
- `P(C_r | D)` = probabilidade do time atacante controlar a bola em r (Pitch Control — PPCF de Spearman)
- `P(T_r | D)` = probabilidade do próximo evento on-ball ocorrer em r (Transition Model)

#### 3.2.2 Por que o OBSO é crítico para nós

**Contexto institucional.** O OBSO foi estendido por pesquisadores da UFMG:
- **Rios-Neto, Meira Jr., Vaz-de-Melo (2020)** — *A new look into Off-Ball Scoring Opportunity: taking into account the continuous nature of the game* (Barcelona Analytics in Sports Tomorrow).
- Hugo Rios-Neto cofundou o **SALab/UFMG** e colaborou ativamente no desenho do curso de graduação "Data Science Applied to Football".

Ignorar o OBSO seria deixar de dialogar com a produção científica do laboratório que originou nosso curso. **É praticamente obrigatório citá-lo e considerá-lo como baseline.**

**Contexto técnico.** A fórmula do OBSO é estruturalmente muito similar à nossa PC_xT:

| Componente | OBSO | PC_xT (nossa) |
|-----------|------|---------------|
| Valor da zona | `P(S_r)` — distância ao gol | `xT(x,y)` — Markov sobre progressão |
| Controle espacial | `P(C_r)` = PPCF | Pitch Control (Gandula) |
| Chegada da bola | `P(T_r)` — modelo de transição | (Implícito via eventos do adversário) |

**Diferença substantiva.** O xT captura **valor de ameaça considerando movimentação futura da bola** (via iterações de Markov). O `P(S_r)` captura apenas distância ao gol. Eles medem coisas diferentes:

- OBSO é forte perto do gol mas fraco no meio-campo (limitação conhecida — ver OBPV, Umemoto et al. 2025).
- xT é mais balanceado espacialmente, pois valoriza sequências de construção.

**Para a defesa, isso importa muito:** um volante defensivo faz a maior parte do seu trabalho no meio-campo, onde o OBSO "vê" pouco valor. O xT captura essa zona melhor.

#### 3.2.3 Trabalhos derivados relevantes

- **DRSO** (Umemoto et al., StatsBomb 2023) — extensão defensiva do OBSO via contrafactuais. **É o trabalho mais parecido com o nosso DEI, mas usa OBSO em vez de xT.**
- **OBPV** (Umemoto et al., 2025) — generaliza o OBSO substituindo o Score model por um Field Value model (que valoriza o campo inteiro, não só perto do gol). Motivação: a mesma limitação do OBSO perto vs longe do gol.
- **BIMOS / BMOS** (Kono & Fujii, 2024) — adaptação do OBSO para basquete, considerando interceptação de passes.
- **C-OBSO** (Teranishi et al., 2022) — versão que mede oportunidades criadas para companheiros.
- **EF-OBSO** (Umemoto & Fujii) — versão para dados incompletos (StatsBomb 360).

---

### 3.3 Mapa do estado da arte

```
              VALOR DA ZONA
              (o que é valioso?)
                    │
    ┌───────────────┼───────────────┐
    │                               │
  xG              xT              OBSO
 (pontual,     (progressão,    (scoring prob,
  chute)       Markov, grid)   distância ao gol)
    │                               │
    └───────────┬───────────────────┘
                │
         ┌──────┴──────┐
         │             │
    EVENTO-ONLY    EVENTO + TRACKING
         │             │
    ┌────┴────┐  ┌─────┴─────────┐
    │         │  │               │
  VAEP      DAxT  EPV/PC      OBSO/DRSO
 (todas)  (def)  (superfície)  (off-ball)
                    │
                    └─────── NOSSA PROPOSTA ───┐
                                               │
                                        DEI = xT × PC + attribution
                                        (DEFENSIVA off-ball
                                         com xT como valor de zona)
```

**Gaps identificados e como os endereçamos:**

| Gap | O que falta na literatura | Como o DEI ataca |
|-----|---------------------------|------------------|
| G1 | DAxT usa só eventos; perde contexto espacial | Adicionamos PC (tracking) |
| G2 | DEFCON atribui por receiver probability, requer GNN | Atribuímos via PC decomposto — analítico, interpretável |
| G3 | CDHMM restrito a set pieces | Operamos em open play |
| G4 | OBSO/DRSO usam P(S_r), fracos longe do gol | Usamos xT, melhor balanceado |
| G5 | Nenhum trabalho cruza xT com PC decomposto para defesa individual | **Nossa contribuição central** |

---

## 4. Gap Identificado e Diferencial Científico

### 4.1 O que é original no nosso trabalho

1. **Primeira fusão explícita de xT (evento) × PC (tracking) para defesa individual.** Os artigos existentes ou usam OBSO (baseado em P(S_r), que é limitado longe do gol) ou usam EPV via GNN (complexo, caixa-preta), ou usam xT sem PC (DAxT, só on-ball).

2. **Conceito de SOA — Sequência Ofensiva Ameaçadora.** Filtro original baseado em ΔxT acumulado para isolar posses que realmente geram ameaça, descartando posse estéril. Ninguém usa ΔxT como gatilho explícito para segmentação.

3. **Métricas complementares DEI contínuo + DEI discreto.** Captura a dinâmica off-ball (contínuo, sobre frames) e a efetividade em eventos-chave (discreto, nos eventos ofensivos).

4. **Abordagem descritiva.** Sem treinar ML. Todos os modelos são analíticos (Markov, físico). Reproduzível, interpretável, sem caixa-preta.

5. **Ablação contra OBSO.** Demonstra empiricamente quando a escolha de `valor da zona` (xT vs P(S_r)) importa para avaliação defensiva.

### 4.2 Posicionamento em relação ao OBSO (ponto crítico)

O OBSO não é concorrente — é **baseline comparativo direto**. A narrativa que construiremos é:

> *"OBSO e seus derivados (DRSO, OBPV) usam `P(S_r)` como valor de zona, o que é limitado pela distância ao gol. Propomos substituir esse componente por `xT` de Karun Singh, que captura o valor de ameaça considerando a progressão esperada da bola. Mostramos que essa substituição melhora a avaliação defensiva, especialmente para defensores que atuam fora da área — CBs construtores, volantes, laterais."*

Isso posiciona nossa contribuição como uma **extensão natural** do trabalho do SALab/UFMG (Rios-Neto), não como concorrência.

---

## 5. Modelagem Detalhada do DEI

### 5.1 Visão geral do pipeline

```
┌──────────────────────────────────────────────────────────────────┐
│  ① DADOS                                                          │
│  ┌─────────────┐   ┌──────────────┐                               │
│  │ Tracking    │   │ Evento       │                               │
│  │ PFF FC      │   │ Gradient v2.6│                               │
│  │ 30 fps      │   │              │                               │
│  │ 4 temp. PL  │   │ 4 temp. PL   │                               │
│  └──────┬──────┘   └──────┬───────┘                               │
│         │                 │                                        │
│         └──────┬──────────┘                                        │
│                ▼                                                   │
│  ② PRÉ-PROCESSAMENTO (Gandula)                                    │
│  • Sincronização tracking ↔ eventos                                │
│  • Cálculo de velocidade e aceleração                              │
│  • Normalização de coordenadas                                     │
│                │                                                   │
│        ┌───────┴────────┐                                         │
│        ▼                ▼                                          │
│  ③ MODELOS BASE                                                   │
│  ┌───────────────┐ ┌───────────────┐ ┌────────────────┐          │
│  │ xT de Karun   │ │ Pitch Control │ │ OBSO           │          │
│  │ Singh         │ │ decomposto    │ │ (baseline)     │          │
│  │               │ │ por jogador   │ │                │          │
│  │ Input: evento │ │               │ │ P(S) × P(C) ×  │          │
│  │ Grid 12×8     │ │ I_j(x,y,t)    │ │  P(T)          │          │
│  └───────┬───────┘ └───────┬───────┘ └────────┬───────┘          │
│          │                 │                  │                   │
│          └────────┬────────┴──────────────────┘                   │
│                   ▼                                                │
│  ④ SEGMENTAÇÃO E FUSÃO (contribuição original)                    │
│                                                                    │
│  a) Extrair possession chains do adversário                        │
│  b) Calcular ΔxT acumulado de cada chain                           │
│  c) Classificar como SOA se ΣΔxT > τ                               │
│  d) Para cada SOA:                                                 │
│     • Superfície PC_xT(x,y,t) = xT(x,y) × PC_atk(x,y,t)           │
│     • Responsabilidade Resp_j = I_j / Σ I_k                        │
│     • DEI_j contínuo e DEI_j discreto                              │
│                   │                                                │
│                   ▼                                                │
│  ⑤ VALIDAÇÃO (6 níveis)                                            │
│  Face validity → Correlações → Ablação → Consistência →            │
│  Discriminação → Predição                                          │
│                                                                    │
└──────────────────────────────────────────────────────────────────┘
```

### 5.2 Expected Threat (xT) do adversário

O xT mede o valor ofensivo esperado de cada zona do campo. Dividindo o campo em grid `M × N`:

```
xT(x,y) = s(x,y) · g(x,y) + m(x,y) · Σ_z T(x,y → z) · xT(z)
```

Onde:
- `s(x,y)` = fração de vezes que a bola é chutada da zona `(x,y)`
- `g(x,y)` = probabilidade de gol dado chute dali (xG médio)
- `m(x,y) = 1 − s(x,y)` = fração de vezes que a bola é movida
- `T(x,y → z)` = probabilidade de transição para zona `z`

**Parâmetros:**
- Grid: **12×8** (escolha mais robusta para volume moderado de dados) ou **16×12** (padrão de Karun Singh)
- Iteração: até convergência (~40-50 iterações, critério: mudança máxima entre iterações < 1e-6)
- Entrada: passes, dribles bem-sucedidos e chutes dos dados de evento

**ΔxT de uma ação:**

```
ΔxT(e) = xT(zona_destino) − xT(zona_origem)
```

Uma ação que avança a bola do meio-campo para a área tem ΔxT alto. Um passe lateral tem ΔxT ~ 0.

### 5.3 Pitch Control decomposto por jogador

O Pitch Control modela a probabilidade de cada ponto do campo ser controlado por cada time/jogador, dado posições e velocidades.

**Para a nossa fórmula precisamos da influência individual:**

```
I_j(x,y,t) ∈ ℝ₊   — campo de influência do jogador j no ponto (x,y), instante t
```

Tal que, para o time defensor:

```
PC_def(x,y,t) = f(I_1, I_2, ..., I_11)
```

Onde `f` é tipicamente uma soma (modelos aditivos como Fernández-Bornn) ou um softmax.

**⚠️ Ponto a verificar:** A Gandula expõe `I_j` individualmente? Se não, precisaremos:
- Caso modelo Fernández-Bornn: implementar `I_j` como gaussiana elíptica explícita (~50 linhas).
- Caso modelo Spearman (PPCF): implementar via time-to-intercept individual.

**Detalhes do modelo a usar (provável que seja o da Gandula):**

Influência gaussiana Fernández-Bornn (2018):

```
I_j(x,y,t) = (1/(2π|Σ_j|^0.5)) · exp(-0.5 · (p - μ_j)ᵀ Σ_j⁻¹ (p - μ_j))
```

Onde:
- `μ_j` = posição projetada do jogador j (posição atual + velocidade × Δt)
- `Σ_j` = covariância dependente da velocidade (esticada no eixo do movimento)

Depois, normalização por time:

```
PC_atk(x,y,t) = Σ_{i ∈ atacantes} I_i / (Σ_{i ∈ atacantes} I_i + Σ_{j ∈ defensores} I_j)
PC_def(x,y,t) = 1 − PC_atk(x,y,t)
```

### 5.4 Segmentação em SOAs

**Definição operacional.** Uma Sequência Ofensiva Ameaçadora (SOA) é uma possession chain do adversário tal que:

```
ΣΔxT = Σ_{e ∈ chain} [xT(destino_e) − xT(origem_e)] > τ
```

**Valores iniciais sugeridos para τ:**

| Valor de τ | Comportamento | Uso |
|------------|---------------|-----|
| 0.02 | Permissivo, ~80% das chains viram SOA | Baseline inferior |
| 0.05 | Equilibrado, ~50% das chains | **Valor de partida recomendado** |
| 0.10 | Conservador, só construções claras | Baseline superior |
| 0.15 | Muito restritivo, só chances óbvias | Análise de sensibilidade |

**Análise de sensibilidade** será realizada variando τ ∈ {0.02, 0.05, 0.10, 0.15} e verificando estabilidade dos rankings top-20 (via Spearman).

**Possession chain** = sequência contígua de ações do mesmo time, terminando quando (a) adversário recupera, (b) bola sai, (c) falta, (d) gol.

### 5.5 Fórmula do DEI — Discreto e Contínuo

#### 5.5.1 Responsabilidade defensiva

Três formulações a comparar:

**Versão A — PC normalizado (baseline):**

```
Resp^A_j(x,y,t) = I_j(x,y,t) / Σ_{k ∈ def} I_k(x,y,t)
```

**Versão B — proximidade (alternativa):**

```
Resp^B_j(x,y,t) = (1/d_j^α) / Σ_{k ∈ def} (1/d_k^α)
```

Onde `d_j` é a distância euclidiana do defensor j à zona (x,y), e α = 2 (padrão).

**Versão C — híbrida:**

```
Resp^C_j = β · Resp^A_j + (1−β) · Resp^B_j
```

Com β ∈ [0,1] sendo hiperparâmetro.

**Abordagem do artigo.** Começar com A (defensável via Fernández et al.), e reportar B como análise de sensibilidade. O DEFCON usa essencialmente uma Versão C sofisticada via receiver probability — citar e comparar.

#### 5.5.2 DEI Discreto (por evento ofensivo)

Para cada evento `e` de um adversário dentro de uma SOA:

```
DEI_discreto_j(e) = ΔxT(e) × (1 − PC_def_j_médio(loc(e), [t_e − Δ, t_e + Δ]))
```

Onde:
- `loc(e)` é a zona de destino do evento
- Δ = 1 segundo (30 frames), janela temporal para evitar problema do frame único
- `PC_def_j_médio` = média da contribuição do defensor j ao PC total na zona nesse intervalo

**Interpretação:** Quanto de ameaça pontual "passou" pelo controle do defensor j. Alto se ΔxT foi alto E o defensor não controlava a zona.

**Sinal:** DEI discreto é sempre ≥ 0 e mede "ameaça permitida" — valores baixos são bons para o defensor.

#### 5.5.3 DEI Contínuo (por SOA)

Para cada SOA, somando sobre frames:

```
DEI_continuo_j(SOA) = -Σ_{t ∈ SOA} ΔPC_xT_atk(t) · Resp_j(t) · w(t)
```

Onde:
- `PC_xT_atk(x,y,t) = xT(x,y) × PC_atk(x,y,t)` é a superfície de "ameaça controlada pelo ataque"
- `ΔPC_xT_atk(t)` é a variação agregada dessa superfície entre frames consecutivos
- `Resp_j(t)` é a responsabilidade do defensor j (versão A, B ou C)
- `w(t)` é um peso temporal (1 em baseline, ΔxT em versão ponderada)
- O sinal negativo garante que DEI > 0 quando o defensor reduz ameaça

**Interpretação:** Quanto o defensor j influenciou a **evolução** da ameaça ao longo de toda a sequência, positivo quando ele contribui para reduzir.

#### 5.5.4 Agregações e normalizações

```
DEI_total_j(jogo) = Σ_{SOA} DEI_j(SOA)
DEI_total_j(temporada) = Σ_{jogo} DEI_j(jogo)

DEI_por_90_j = DEI_total_j(temporada) · (90 / minutos_jogados_j)
DEI_por_SOA_j = DEI_total_j(temporada) / SOAs_enfrentadas_j
```

**Reportar sempre o trio:**

1. `DEI_por_90` — volume × eficiência
2. `DEI_por_SOA` — eficiência condicional pura (corrige viés de times dominantes)
3. `SOAs_por_90` — volume isolado, para contextualizar

### 5.6 Baseline DEI-OBSO

Substituindo xT por OBSO no pipeline acima:

```
PC_OBSO_atk(x,y,t) = OBSO(x,y,t) × PC_atk(x,y,t)
```

Mas como OBSO já contém PC multiplicado em si (P(C_r)), isso **duplicaria o termo**. A forma correta de substituir é usar apenas `P(S_r) × P(T_r)` como "valor da zona":

```
valor_OBSO(x,y,t) = P(S_r | D) × P(T_r | D)
```

Depois:

```
PC_OBSO_adv(x,y,t) = valor_OBSO(x,y,t) × PC_atk(x,y,t)
DEI_OBSO_j(SOA) = -Σ ΔPC_OBSO_adv(t) · Resp_j(t) · w(t)
```

Isso mantém o paralelismo metodológico e torna a comparação limpa: **mudamos apenas o que define "valor da zona"** (xT vs OBSO sem PC).

### 5.7 Decisões de Design Consolidadas

| Decisão | Escolha | Justificativa |
|---------|---------|---------------|
| Definição de momento ofensivo | Possession chain + filtro ΔxT (SOA) | Base sólida + filtro original |
| Temporalidade do PC | Janela temporal [-1s, +1s] no discreto; integral no contínuo | Evita problema do frame único |
| Unidade de análise | SOA | Foca no que importa, ignora posses inofensivas |
| Tipo de projeto | Construção de métrica (descritivo) | Interpretável, reprodutível, sem ML treinado |
| Atribuição individual | `Resp^A` (PC normalizado) como principal, `Resp^B` (proximidade) como ablação | Defensável pela literatura + sensibilidade |
| Valor de zona principal | xT de Karun Singh | Melhor balanceado espacialmente |
| Baseline de zona | OBSO (P(S) × P(T)) | Diálogo com SALab/UFMG |
| Grid xT | 12×8 | Robusto para volume moderado |
| Normalização reportada | DEI/90, DEI/SOA, SOAs/90 | Corrige viés de times dominantes |
| Threshold τ (SOA) | 0.05 de partida, sensibilidade em {0.02, 0.05, 0.10, 0.15} | Empírico |

---

## 6. Metodologia de Implementação

### 6.1 Dados

| Item | Especificação |
|------|---------------|
| Tracking | PFF FC, 30 fps, 4 temporadas Premier League |
| Eventos | Gradient v2.6, 4 temporadas Premier League |
| Sincronização | Via Gandula (confirmar!) |
| Amostra MVP | 1 temporada (~380 jogos) |
| Amostra final | 4 temporadas (~1520 jogos) |

**Pendências de acesso:**
- Validar credenciais S3 para PFF
- Confirmar que eventos Gradient estão sincronizados com tracking na Gandula
- Confirmar decomposição de PC por jogador na Gandula

### 6.2 Ferramentas

- **Python 3.10+**
- **Gandula** (SALab/UFMG) — sincronização, PC, visualização
- **pandas, numpy** — manipulação de dados
- **scipy** — cálculos numéricos, interpolação
- **matplotlib, mplsoccer** — visualização
- **scikit-learn** — correlações, regressões simples
- **jupyter notebook** — prototipagem, relatórios intermediários

Opcionais (avaliar necessidade):
- **socceraction** — implementação de referência de VAEP/xT
- **kloppy** — se precisar lidar com formatos adicionais
- **plotly** — visualizações interativas

### 6.3 Arquitetura de código proposta

```
dei_project/
├── data/
│   ├── raw/              # dados originais da Gandula
│   ├── processed/        # xT grids, SOAs extraídas, etc.
│   └── cache/            # cache de computações pesadas
├── src/
│   ├── __init__.py
│   ├── loader.py         # wrappers da Gandula, I/O
│   ├── xt.py             # modelo xT completo
│   ├── pitch_control.py  # PC decomposto por jogador (se não vier da Gandula)
│   ├── obso.py           # modelo OBSO (baseline)
│   ├── soa.py            # detecção de possession chains e SOAs
│   ├── dei.py            # cálculo do DEI discreto, contínuo, agregações
│   ├── responsibility.py # fórmulas A, B, C
│   ├── validation.py     # face validity, correlações, ablações
│   └── viz.py            # heatmaps, timelines, campo
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_xt_model.ipynb
│   ├── 03_pitch_control.ipynb
│   ├── 04_soa_detection.ipynb
│   ├── 05_dei_pipeline.ipynb
│   └── 06_validation.ipynb
├── tests/
│   ├── test_xt.py
│   ├── test_soa.py
│   ├── test_dei.py        # casos sintéticos para validar sinal/magnitude
│   └── ...
├── results/
│   ├── rankings/
│   ├── figures/
│   └── tables/
├── paper/
│   ├── main.tex
│   ├── sections/
│   └── figures/
├── requirements.txt
└── README.md
```

### 6.4 Ordem de implementação (dependências)

```
Fase 1 (independente): Pode ser feita em paralelo
├── xT baseline         ← só precisa de dados de evento
└── SOA detection       ← só precisa de xT + possession chains
Fase 2 (depende da Gandula validada):
├── PC via Gandula      ← wrapper sobre a biblioteca
└── PC decomposto       ← se Gandula não expuser, reimplementar
Fase 3 (depende de 1 e 2):
├── Fusão PC_xT
├── Cálculo do DEI discreto e contínuo
└── OBSO baseline
Fase 4 (depende de 3):
├── Agregações por jogador/time/temporada
├── Validações (todos os 6 níveis)
└── Visualizações do paper
Fase 5: Escrita do paper
```

### 6.5 Testes em dados sintéticos (antes dos dados reais)

**Importante para não perder tempo depurando em 137 milhões de frames.**

Criar 3-5 cenários sintéticos com resultado esperado conhecido:

1. **Cenário 1 — Defensor perfeito.** Atacante progride (ΔxT alto), defensor tem PC ≈ 1 em todas as zonas de ameaça. DEI esperado: alto positivo.
2. **Cenário 2 — Defensor ausente.** Atacante progride, defensor tem PC ≈ 0 em todas as zonas. DEI esperado: próximo de 0 (não é penalizado porque não é "responsável").
3. **Cenário 3 — Dois defensores compartilham responsabilidade.** Ambos com PC 0.5 na zona ameaçada. DEI deve ser dividido igualmente.
4. **Cenário 4 — Não-SOA.** Posse sem ΔxT positivo (todos passes recuados). DEI não deve ser calculado.
5. **Cenário 5 — Gol contra o defensor.** SOA termina em gol, ΔxT muito alto. DEI deve ter magnitude substancial.

---

## 7. Estratégia de Validação

### 7.1 Pirâmide de validação

```
                    ┌─ Nível 6: Poder Preditivo ─┐
                    │   DEI(T) → sofridos(T+1)?  │   [Opcional]
                   ┌┴────────────────────────────┴┐
                   │   Nível 5: Discriminação     │
                   │   DEI distingue perfis?       │
                  ┌┴──────────────────────────────┴┐
                  │   Nível 4: Consistência         │
                  │   DEI estável entre temporadas? │
                 ┌┴────────────────────────────────┴┐
                 │   Nível 3: ABLAÇÃO (central)      │
                 │   DEI > xT-only E > PC-only?      │
                ┌┴──────────────────────────────────┴┐
                │   Nível 2: Correlações              │
                │   DEI ~ gols sofridos, valor mercado│
               ┌┴────────────────────────────────────┴┐
               │   Nível 1: Face Validity              │
               │   Rankings fazem sentido?             │
               └───────────────────────────────────────┘
```

### 7.2 Nível 1 — Face Validity

**Pergunta:** "Os top defensores segundo o DEI são nomes reconhecidos?"

**Método:**
- Ranquear top-20 defensores da PL por temporada segundo DEI/90 e DEI/SOA
- Verificar presença de nomes como Van Dijk, Dias, Saliba, Gvardiol, Rodri, Kanté, etc.
- Cruzar com rankings de especialistas (FBRef, WhoScored, The Athletic)

**Critério:** subjetivo — "faz sentido?". Se o #1 for um lateral de time rebaixado, há problema metodológico.

### 7.3 Nível 2 — Correlações com Outcomes

| Teste | X | Y | Expectativa |
|-------|---|---|-------------|
| 2a | DEI/90 médio dos defensores do time | Gols sofridos/jogo | r < -0.3 |
| 2b | DEI/90 médio dos defensores do time | xGA/jogo | r < -0.3 |
| 2c | DEI/90 individual (top 50) | Valor de mercado (Transfermarkt) | r > 0.3 |
| 2d | DEI/SOA individual (top 50) | Valor de mercado | r > 0.3 (possivelmente maior que 2c) |
| 2e | DEI individual | Minutos jogados | r > 0.2 (melhores jogam mais) |

**Benchmark:** DAxT atinge r = 0.533 com valor de mercado. Meta: ≥ 0.4.

### 7.4 Nível 3 — Ablação (prova central do artigo)

**Esta é a tabela mais importante do paper.**

| Modelo | Fórmula | Correlação com outcome |
|--------|---------|------------------------|
| **DEI-xT** (proposta) | ΔxT × PC-responsabilidade | r = **X** |
| **DEI-OBSO** (baseline SALab) | valor_OBSO × PC-responsabilidade | r = **Y** |
| **xT-only** | ΔxT × (1/11 atribuição uniforme) | r = **Z** |
| **PC-only** | ΔPC × responsabilidade (sem ponderar por ameaça) | r = **W** |
| **Traditional** | Tackles + Int / 90 | r = **V** |

**Critérios de sucesso (em ordem de importância):**

1. DEI-xT ≥ xT-only E ≥ PC-only → **fusão é necessária (H3 confirmada)**
2. DEI-xT ≠ DEI-OBSO em rankings top-20 → **escolha de valor de zona importa (H5 confirmada)**
3. DEI-xT ≥ DEI-OBSO fora da área → **xT melhor que OBSO longe do gol**
4. DEI-xT > Traditional → **captura algo que métricas simples não capturam**

### 7.5 Nível 4 — Consistência Temporal

Para cada jogador que permaneceu no mesmo time por ≥ 2 temporadas consecutivas, calcular:

```
r = Pearson(DEI_por_90_j(T), DEI_por_90_j(T+1))
```

Agregar sobre todos os jogadores. **Meta: r > 0.5.**

Interpretação: métricas de habilidade devem ter consistência temporal razoável (valor de mercado tem r ~ 0.7; xG/90 tem r ~ 0.6).

### 7.6 Nível 5 — Discriminação de Perfis

**Testar se DEI distingue:**

- Por posição: CB vs FB vs CDM vs CM — padrões diferentes esperados em termos de volume, localização, zona de suporte
- Por estilo: comparar zagueiros líbero (Van Dijk) vs zagueiros duros (Kanté) — DEI total pode ser similar mas perfil espacial diferente
- Por time: City (defende com bola) vs Burnley (defende sem bola) — DEI/90 vs DEI/SOA diferem

**Método:** heatmaps de DEI por zona do campo, agrupados por posição/perfil.

### 7.7 Nível 6 — Poder Preditivo (opcional)

Se sobrar tempo, treinar regressão simples:

```
sofridos_time(T+1) ~ β_0 + β_1 · DEI_médio_time(T) + β_2 · controles + ε
```

Controles: xGA(T), força do ataque(T), orçamento.

Comparar R² com modelo sem DEI.

**Meta:** R² aumenta em ≥ 3 pontos percentuais.

---

## 8. Plano de Execução

### 8.1 Visão geral

**8 semanas × 5 pessoas = 40 pessoa-semanas disponíveis.**

Estimativa de esforço necessário:
- Setup + infraestrutura: 6 pessoa-semanas
- Modelos base (xT, PC, OBSO): 10 pessoa-semanas
- Fusão e DEI: 8 pessoa-semanas
- Validação: 8 pessoa-semanas
- Escrita + figuras: 6 pessoa-semanas
- **Total estimado: 38 pessoa-semanas**

Sobra ~2 pessoa-semanas de margem — apertado mas viável.

### 8.2 Divisão em frentes (sugestão)

Cada pessoa tem uma frente **principal** (responsável) e uma **secundária** (apoio/revisão). As frentes podem ser rebalanceadas após a primeira semana conforme interesse e habilidades.

| Frente | Principal | Secundária | Entregas |
|--------|-----------|------------|----------|
| **F1: Dados + Gandula** | Pessoa A | Pessoa B | Pipeline de carregamento, sincronização validada, exploração inicial |
| **F2: xT + SOA** | Pessoa B | Pessoa C | Modelo xT calibrado na PL, detecção de SOAs, análise de τ |
| **F3: Pitch Control + OBSO** | Pessoa C | Pessoa A | PC decomposto por jogador, OBSO funcional, validação sintética |
| **F4: DEI + Agregações** | Pessoa D | Pessoa E | Pipeline completo do DEI, ranking de jogadores |
| **F5: Validação + Paper** | Pessoa E | Pessoa D | Correlações, ablações, figuras, redação |

**Observação:** As frentes se sobrepõem no tempo — não são sequenciais. A pessoa D começa a pensar em agregações desde a semana 3, por exemplo.

### 8.3 Cronograma de 8 semanas

**Marco principal: MVP funcional na semana 4**, rodando em 1 jogo de ponta a ponta, com resultados (mesmo que não validados). A partir dali, o trabalho é escalar e validar.

```
┌────────┬──────────────────────────────────────────────────────────┐
│ Sem 1  │  SETUP GERAL                                              │
│        │  • Todos: ler PROPOSTA_FINAL + este documento             │
│        │  • F1: acesso aos dados, Gandula funcional                │
│        │  • F2: começar xT sobre subset                            │
│        │  • F3: explorar APIs de PC da Gandula                     │
│        │  • F4, F5: ler artigos baseline, preparar estrutura repo  │
│        │  • Entrega: ambiente + 1 jogo carregado                   │
├────────┼──────────────────────────────────────────────────────────┤
│ Sem 2  │  MODELOS BASE I                                           │
│        │  • F2: xT grid funcional em 1 temporada                   │
│        │  • F3: PC individual (via Gandula ou reimplementação)     │
│        │  • F2+F4: possession chains extraídas                     │
│        │  • F5: README, setup tests                                │
│        │  • Entrega: xT + PC gerando outputs no mesmo jogo         │
├────────┼──────────────────────────────────────────────────────────┤
│ Sem 3  │  MODELOS BASE II + SOA                                    │
│        │  • F2: SOA detection implementada                         │
│        │  • F3: OBSO baseline funcional                            │
│        │  • F4: esqueleto do dei.py, cenários sintéticos            │
│        │  • F5: começar draft do Related Work                      │
│        │  • Entrega: todas as dependências do DEI prontas         │
├────────┼──────────────────────────────────────────────────────────┤
│ Sem 4  │  MVP — FUSÃO E DEI EM 1 JOGO                              │
│        │  • F4: DEI discreto funcional em 1 jogo                   │
│        │  • F4: DEI contínuo funcional em 1 jogo                   │
│        │  • F5: primeiros heatmaps e visualizações                 │
│        │  • Entrega: MVP rodando ponta-a-ponta                     │
│        │  ★ CHECKPOINT: reuniar grupo + apresentar MVP             │
├────────┼──────────────────────────────────────────────────────────┤
│ Sem 5  │  ESCALA + VALIDAÇÃO I                                     │
│        │  • F1: rodar pipeline em 1 temporada completa             │
│        │  • F5: face validity (Nível 1), correlações (Nível 2)     │
│        │  • F4: análise de sensibilidade de τ                      │
│        │  • F2: ajustes no xT se necessário                        │
│        │  • Entrega: rankings de 1 temporada + correlações          │
├────────┼──────────────────────────────────────────────────────────┤
│ Sem 6  │  VALIDAÇÃO II — ABLAÇÕES                                  │
│        │  • F5: ablação completa (DEI vs xT-only vs PC-only vs     │
│        │         DEI-OBSO vs Traditional)                          │
│        │  • F4: análises por posição/estilo (Nível 5)              │
│        │  • F5: consistência temporal entre temporadas (Nível 4)   │
│        │  • Entrega: tabela central de ablação + figuras           │
├────────┼──────────────────────────────────────────────────────────┤
│ Sem 7  │  ESCRITA DO PAPER I + ANÁLISES COMPLEMENTARES             │
│        │  • F5 (todos): draft completo do paper                    │
│        │  • F4: estudos de caso (2-3 jogadores emblemáticos)       │
│        │  • F3: verificar tudo rodou em 4 temporadas se possível   │
│        │  • Entrega: draft v1 do paper                             │
├────────┼──────────────────────────────────────────────────────────┤
│ Sem 8  │  POLIMENTO E ENTREGA                                      │
│        │  • Revisão do paper (todos)                               │
│        │  • Ajustes em figuras e tabelas                           │
│        │  • Checklist final                                        │
│        │  • Entrega: paper final                                   │
└────────┴──────────────────────────────────────────────────────────┘
```

### 8.4 Rotina de grupo sugerida

- **Reunião semanal de 1h** (segunda ou sexta): cada pessoa relata progresso, bloqueios, próximos passos.
- **Canal de comunicação rápida** (WhatsApp/Slack/Discord) para perguntas.
- **Pair programming** em pontos críticos (ex: F2+F3 na semana 2, F4+F5 na semana 4).
- **Code review obrigatório** para commits em `src/` — ao menos 1 aprovação.

### 8.5 Ambiente técnico

- **Git** + repositório no GitHub (privado, ou público se permitido pela disciplina).
- **Branch por frente** (`f1-data`, `f2-xt`, etc.), PRs para `main`.
- **GitHub Actions** para rodar testes automaticamente (opcional mas recomendado).
- **Jupyter Notebooks** para exploração; código "estável" migra para `src/`.
- **Convenção:** notebooks nunca modificam `src/` — sempre importam.

---

## 9. Estrutura do Artigo Final

### 9.1 Formato sugerido

- **Comprimento:** 8-10 páginas (formato de workshop / short paper)
- **Formato:** padrão de conferência de sports analytics (ACM / LNCS)
- **Idioma:** inglês (recomendado para potencial submissão futura) ou português (se a disciplina preferir)

### 9.2 Estrutura

```
1. Introduction
   - Por que avaliação defensiva importa
   - Limitações das métricas atuais (on-ball only, set-piece only, GNN-heavy)
   - Contribuição: fusão inédita xT × PC, alternativa ao OBSO

2. Related Work
   2.1 Métricas ofensivas: xG, xT, VAEP, EPV
   2.2 Métricas defensivas on-ball: DAxT, VAEP defensivo
   2.3 Métricas defensivas off-ball: OBSO, DRSO, DEFCON, CDHMM
   2.4 Gap: nenhum trabalho cruza xT com PC decomposto para defesa individual

3. Methodology
   3.1 Data (PFF tracking + Gradient events, 4 temporadas PL)
   3.2 Expected Threat model
   3.3 Pitch Control model (decomposição individual)
   3.4 OBSO baseline
   3.5 Offensive Sequence Detection (SOA)
   3.6 DEI: Defensive Effectiveness Index
       3.6.1 Responsibility attribution
       3.6.2 DEI continuous
       3.6.3 DEI discrete
       3.6.4 Aggregations

4. Experimental Setup
   4.1 Dataset description
   4.2 Baselines e ablações
   4.3 Evaluation metrics

5. Results
   5.1 DEI rankings e face validity
   5.2 Correlação com gols sofridos e valor de mercado
   5.3 Ablação central: DEI vs xT-only vs PC-only vs DEI-OBSO vs Traditional
   5.4 DEI-xT vs DEI-OBSO: onde diferem?
   5.5 Análise por posição
   5.6 Estudos de caso (Van Dijk, Kanté, etc.)
   5.7 Consistência temporal

6. Discussion
   - O que o DEI captura que outras métricas não capturam
   - Quando usar xT vs OBSO
   - Limitações (atribuição coletivo vs individual, contexto tático, volume defensivo)

7. Conclusion
   - Contribuições: SOA, fusão xT × PC, ablação empírica vs OBSO
   - Trabalho futuro: role-conditioned attribution (CDHMM-style), ML para mover de descritivo para preditivo, extensão para outras ligas
```

### 9.3 Figuras essenciais

1. **Figura 1** — Diagrama do pipeline DEI (pode ser o da seção 5.1)
2. **Figura 2** — Exemplo visual de uma SOA com heatmaps de xT, PC, PC_xT sobrepostos
3. **Figura 3** — Ablação (tabela + gráfico de barras com correlações)
4. **Figura 4** — Heatmaps de DEI por zona para 3-4 defensores emblemáticos
5. **Figura 5** — Consistência temporal (scatter DEI(T) vs DEI(T+1))
6. **Figura 6** — Sensibilidade do τ (rankings mudam?)
7. **Figura 7** — DEI-xT vs DEI-OBSO (scatter plot dos rankings top-50)

### 9.4 Tabelas essenciais

- **Tabela 1** — Descrição do dataset (jogos, jogadores, SOAs por temporada)
- **Tabela 2** — Ablação: correlações de todos os modelos com outcomes
- **Tabela 3** — Top-20 defensores por DEI/90 e DEI/SOA
- **Tabela 4** — Consistência temporal por posição

---

## 10. Riscos, Pendências e Mitigações

### 10.1 Riscos técnicos

| Risco | Probabilidade | Impacto | Mitigação |
|-------|---------------|---------|-----------|
| Gandula não expõe PC decomposto | Média | Alto | Implementar Fernández-Bornn em ~50 linhas |
| Dados S3 com autenticação problemática | Média | Alto | Começar acesso semana 1; alternativa: trabalhar localmente com subset |
| Sincronização tracking-evento tem bugs | Baixa | Alto | Validar em amostra pequena na semana 1 |
| DEI não correlaciona com outcomes (ablação falha) | Média | Médio | Ter responsabilidade B como plano B; reportar como achado se acontecer |
| Volume de dados inviabiliza rodar em 4 temporadas | Baixa | Médio | Focar em 1 temporada no paper; 4 temporadas = trabalho futuro |
| OBSO difícil de implementar do zero | Baixa | Baixo | Já existe implementação pública (LaurieOnTracking); reaproveitar |
| Um membro do grupo sai/fica doente | Média | Médio | Frentes têm backup; reuniões semanais ajudam redistribuir |

### 10.2 Riscos metodológicos

| Risco | Mitigação |
|-------|-----------|
| Responsabilidade A (PC normalizado) pode penalizar pouco defensor ausente | Reportar Resp B como sensibilidade; discutir na limitations |
| Viés contra times dominantes (poucas SOAs) | Reportar DEI/SOA além de DEI/90 |
| DEI discreto e contínuo podem discordar | Analisar correlação entre eles; reportar ambos |
| Threshold τ sensível | Análise de sensibilidade formalizada |

### 10.3 Pendências a resolver na semana 1

1. ✅ Validar acesso a dados PFF (S3)
2. ✅ Validar sincronização tracking-evento na Gandula
3. ✅ Verificar decomposição individual de PC na Gandula
4. ✅ Definir divisão de frentes do grupo
5. ✅ Criar repositório Git com estrutura inicial
6. ✅ Cada pessoa lê os 6 artigos baseline + este documento
7. ✅ Ler o paper do Rios-Neto sobre OBSO contínuo
8. ✅ Acesso a ranking de valor de mercado (Transfermarkt scraper ou dataset)

---

## 11. Glossário e Notação

### 11.1 Abreviações

| Sigla | Significado |
|-------|-------------|
| xT | Expected Threat |
| xG | Expected Goals |
| xGA | Expected Goals Against |
| PC | Pitch Control |
| PPCF | Potential Pitch Control Field |
| EPV | Expected Possession Value |
| VAEP | Valuing Actions by Estimating Probabilities |
| DAxT | Defensive Action Expected Threat |
| OBSO | Off-Ball Scoring Opportunity |
| DRSO | Defensive Reorganization Scoring Opportunity |
| DEI | **Defensive Effectiveness Index** (nossa métrica) |
| SOA | Sequência Ofensiva Ameaçadora |
| GNN / GAT | Graph Neural Network / Graph Attention Network |
| CDHMM | Covariate-Dependent Hidden Markov Model |
| PL | Premier League |

### 11.2 Notação

| Símbolo | Significado |
|---------|-------------|
| `(x,y)` | Coordenadas espaciais no campo |
| `t` | Tempo (frame de tracking, 30 fps) |
| `j` | Índice de jogador defensor |
| `i` | Índice de jogador atacante |
| `k` | Iteração ou índice genérico |
| `e` | Evento (ação on-ball) |
| `D` | Estado instantâneo do jogo (posições + velocidades) |
| `I_j(x,y,t)` | Influência individual do jogador j |
| `PC_def(x,y,t)` | Pitch Control do time defensor |
| `xT(x,y)` | Expected Threat da zona |
| `ΔxT(e)` | Variação de xT devido ao evento e |
| `Resp_j` | Responsabilidade defensiva do jogador j |
| `τ` | Threshold de ΔxT para classificar SOA |
| `Δ` | Janela temporal no DEI discreto (1s) |
| `w(t)` | Peso temporal no DEI contínuo |

### 11.3 Referências principais

- Decroos et al. (2019) — *Actions Speak Louder than Goals* (VAEP)
- Bransen & Van Haaren (2020) — *Player Chemistry*
- Fernández, Bornn, Cervone (2020) — *EPV Framework*
- Merhej et al. (2021) — *What Happened Next?* (DAxT)
- Kim et al. (2025) — *Better Prevent than Tackle* (DEFCON)
- Groom et al. (2026) — *Off Ball Defensive Role* (CDHMM)
- Spearman (2018) — *Beyond Expected Goals* (OBSO)
- Rios-Neto, Meira Jr., Vaz-de-Melo (2020) — *A New Look into OBSO* (SALab/UFMG)
- Singh (2018) — *Introducing Expected Threat* (blog post)
- Umemoto et al. (2023) — *DRSO: Defensive Reorganization via OBSO Counterfactuals*
- Fernández & Bornn (2018) — *Wide Open Spaces* (Pitch Control original)

---

## Anexo A — Checklist de Entregas por Fase

### Fim da semana 1
- [ ] Acesso aos dados validado
- [ ] Gandula funcionando em 1 jogo
- [ ] Repositório Git com estrutura
- [ ] Todos leram os 6 artigos + OBSO + este documento
- [ ] Divisão de frentes acordada

### Fim da semana 2
- [ ] xT calibrado em 1 temporada
- [ ] PC decomposto por jogador funcionando
- [ ] Possession chains extraídas

### Fim da semana 3
- [ ] SOA detection implementada com τ de partida
- [ ] OBSO baseline rodando
- [ ] Cenários sintéticos de teste prontos

### Fim da semana 4 (MVP)
- [ ] DEI discreto rodando em 1 jogo
- [ ] DEI contínuo rodando em 1 jogo
- [ ] Heatmap visual convincente
- [ ] ★ Reunião de checkpoint do grupo

### Fim da semana 5
- [ ] Pipeline rodando em 1 temporada completa
- [ ] Face validity (top-20 rankings)
- [ ] Correlações com gols sofridos e valor de mercado

### Fim da semana 6
- [ ] Ablação completa (5 modelos × 2-3 métricas)
- [ ] Análise por posição
- [ ] Consistência temporal

### Fim da semana 7
- [ ] Draft v1 do paper
- [ ] Estudos de caso escritos
- [ ] Figuras principais prontas

### Fim da semana 8
- [ ] Paper revisto e polido
- [ ] Tabelas e figuras finais
- [ ] Entrega

---

## Anexo B — Bibliografia para Leitura do Grupo

### Obrigatório (todos)
1. Os 6 artigos baseline (fornecidos no projeto)
2. Este documento consolidado
3. Rios-Neto et al. (2020) — paper de OBSO contínuo do SALab

### Recomendado por frente
- **F1 (Dados):** documentação da Gandula, tutorial do mplsoccer
- **F2 (xT):** blog post original do Karun Singh; socceraction docs
- **F3 (PC):** Spearman (2018) Beyond Expected Goals; Fernández & Bornn (2018) Wide Open Spaces
- **F4 (DEI):** DEFCON completo (atribuição); EPV Fernández (superfícies)
- **F5 (Validação):** DAxT completo (correlação com mercado); CDHMM (ghosting)

### Opcional (para quem quiser ir além)
- Umemoto et al. (2025) — OBPV
- Kono & Fujii (2024) — BIMOS (OBSO em basquete)
- Power et al. (2017) — Not All Passes Are Created Equal

---

**Documento vivo.** Atualizar conforme decisões são tomadas. Versionar no Git junto com o código.

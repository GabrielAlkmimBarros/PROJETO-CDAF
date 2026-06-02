# TP3 — Modelagem e Análise de Dados (Iteração Intermediária)
## DEI — Defensive Effectiveness Index · Grupo 10 · CDAF/UFMG

> Este arquivo tem dois usos:
> 1. **Roteiro de apresentação** (5 min) — fala slide a slide.
> 2. **Brief para o Claude Web** — cole tudo abaixo pedindo "gere slides a partir deste conteúdo" caso queira reestilizar. As 4 figuras estão em `results/tp3_figs/`.
>
> O deck pronto está em **`results/TP3_DEI_Grupo10.pptx`** (8 slides).

---

### Slide 1 — Capa
- **Título:** Pitch-Controlled Expected Threat — DEI (Defensive Effectiveness Index)
- **Subtítulo:** Quantificando a efetividade defensiva individual no futebol cruzando ameaça ofensiva (xT) e controle espacial (Pitch Control)
- **Grupo 10:** Gabriel Alkmim · Rafael Neubaner · Mateus Jesué · Luis Felipe Pimenta · Marcelo Lommez
- Premier League 2024-2025 · 02/06/2026

**Fala (15s):** "Nosso projeto cria uma métrica nova, o DEI, para medir o quanto cada defensor suprime a ameaça do adversário. Hoje mostramos o estado da modelagem e o que ainda falta ajustar."

---

### Slide 2 — Recapitulação: o problema e a métrica
- **Pergunta de pesquisa:** Como quantificar a efetividade defensiva individual, avaliando a capacidade de cada defensor de suprimir o valor ofensivo (xT) do adversário por meio do controle espacial (Pitch Control)?
- Lacuna na literatura: métricas defensivas são *event-only* (DAxT, VAEP) ou caixa-preta (DEFCON/GAT). **Nenhuma cruza xT × Pitch Control para defesa individual.**
- Métricas tradicionais (tackles, interceptações) ignoram a contribuição *off-ball*.
- Conceito: **xT (adversário) × Pitch Control (defensor) = DEI**.

**Fala (40s):** "A avaliação defensiva no futebol ainda é pobre: ou olha só eventos com a bola, ou usa modelos caixa-preta. A nossa ideia é cruzar duas métricas consagradas que nunca foram combinadas — o xT, que mede o valor ofensivo de cada zona, e o Pitch Control, que mede o controle espacial individual. O DEI é essa fusão."

---

### Slide 3 — Estratégia de modelagem
- **Natureza:** construção de métrica (análise descritiva) — não é predição nem classificação.
- **Modelos analíticos, interpretáveis, sem treino de ML:**
  - xT: cadeia de Markov iterativa, grid 16×12 (eventos Gradient v2.6).
  - Pitch Control: campo de influência físico por jogador (tracking PFF, 30 fps), decomponível individualmente.
- **Fusão original:** superfície PC-xT = xT(x,y) × PC_atk ; responsabilidade do defensor = PC_def_j / Σ PC_def.
- **Unidade de análise:** SOA (Sequência Ofensiva Ameaçadora) = possession chain com ΣΔxT > τ, quebrada no OUT para remover escanteios.
- **5 variantes calculadas → desenho de ABLAÇÃO:**
  - `DEI_supr` — fusão completa PC×xT (supressão marginal)
  - `DEI_full` — ocupação de espaço valioso (xT·PC_def)
  - `PC-only` — só controle (ablação: sem valor)
  - `xT-only` — só ameaça (ablação: sem posição)
  - `DEI_disc` — ameaça coberta por evento (discreto)
- **Hipótese central (H3):** a fusão PC×xT supera cada componente isolado — a ser provada pela ablação.

**Fala (55s):** "É um trabalho de construção de métrica, não de ML: usamos dois modelos analíticos e interpretáveis. Calculamos o DEI só dentro das sequências realmente ameaçadoras do adversário, as SOAs. E, de propósito, calculamos cinco variantes — a fusão completa e as versões 'só controle' e 'só ameaça' — para depois fazer uma ablação e provar que a fusão é necessária."

---

### Slide 4 — Pipeline implementado e executado em escala
- Fluxo: EVENTOS → xT (Markov 16×12) → SOA (chains + ΔxT) || TRACKING → Pitch Control por jogador → **FUSÃO → DEI (5 variantes)**.
- **Números reais:** 249 jogos processados · 7.371 linhas jogador×jogo · 523 jogadores · ~74 mil possession chains (variante com OUT).
- Engenharia: runner em batch com checkpoint atômico por jogo, *resume* automático e *sharding* em 6 processos (tmux) — de ~30 h para ~5-6 h.
- Decisão validada: quebrar chains no OUT isola escanteios (Pitch Control em área aglomerada distorce as superfícies). Custo: +26% de chains — tradeoff aceito.

**Fala (45s):** "O pipeline está implementado e rodou em escala: 249 jogos da Premier League, mais de 7 mil registros jogador-jogo. Isso só foi viável com um runner com checkpoint por jogo e paralelização."

---

### Slide 5 — Insights preliminares  → `fig_gk_bias.png` + `fig_cb_rank.png`
- **PROBLEMA central:** goleiros dominam (DEI ~5× maior) — a métrica recompensa **OCUPAR** a zona de maior xT (junto ao gol), não **SUPRIMIR** ameaça.
- **Sinal positivo:** dentro de cada posição os nomes fazem sentido (Guehi, De Ligt, van den Berg no topo dos zagueiros) → o núcleo da ideia tem mérito.

**Fala (50s):** "Aqui está o principal aprendizado. Quando ranqueamos todos os jogadores, os goleiros disparam na frente — não porque defendem melhor, mas porque ocupam a zona de maior xT, junto ao gol. Ou seja, a métrica hoje premia ocupar espaço valioso, não suprimir ameaça. A boa notícia: dentro de cada posição os nomes são plausíveis — entre zagueiros aparecem Guehi e De Ligt no topo —, então a ideia tem fundamento; o que falta é normalização."

---

### Slide 6 — Métricas iniciais I: Ablação (prova central) → `fig_ablacao.png`
- **Por que estas métricas:** rankings → Spearman ρ (monotônica, robusta a outliers); validação de constructo → comparar variantes (ablação) e contra desfechos do time.
- **ACHADO-CHAVE: DEI_supr ≈ PC-only (ρ = 0,99).** A fusão com xT ainda **NÃO** agrega sinal — hoje o DEI é dominado pelo controle bruto de espaço.
- `xT-only` é quase ortogonal às demais (ρ ≈ 0,1): o componente de ameaça existe, mas é abafado na fusão.
- Implicação: **H3 (fusão > componentes) ainda não demonstrada** — é o foco do refinamento.

**Fala (55s):** "Esta é a métrica de avaliação central do artigo: a ablação. Medimos a correlação de Spearman entre as variantes. O resultado é revelador: a fusão completa tem correlação 0,99 com a versão 'só Pitch Control'. Ou seja, hoje o xT quase não muda o resultado — a fusão ainda não está agregando informação. Isso é exatamente o que precisamos consertar."

---

### Slide 7 — Métricas iniciais II: Validação externa → `fig_validacao.png`
- **Teste H2:** DEI do time (jogadores de linha) × gols sofridos por jogo, nos 20 times da PL.
- **Resultado: Spearman ρ = 0,08 (p = 0,73)** — sem relação significativa nem direção consistente.
- Leitura honesta de checkpoint: a métrica ainda **NÃO** valida contra desfecho real — coerente com a ablação.
- Face validity (nível 1) parcial: plausível dentro da posição, quebrado entre posições (goleiros).
- **Diagnóstico:** o problema é de **NORMALIZAÇÃO e PONDERAÇÃO**, não do pipeline — que já roda em escala.

**Fala (40s):** "Também testamos contra a realidade: o DEI do time deveria correlacionar com gols sofridos. Hoje não correlaciona — 0,08, não significativo. Mas isso é coerente com o diagnóstico anterior: o problema não é o pipeline, é normalização e ponderação."

---

### Slide 8 — Próximos passos e cronograma
- **Corrigir o viés de ocupação (prioridade 1):**
  - normalizar por EXPOSIÇÃO e por SOAs em que o jogador se envolveu (`_per_exposure`, `_per_involved`) — exige re-rodar o runner com `n_involved`/`exposure`.
  - tratar/excluir goleiros e ponderar pela linha defensiva.
- **Reformular a fusão** para o xT realmente pesar (hoje `DEI_supr` colapsa em `PC-only`): revisar o termo de supressão marginal PC/(1−PC) e o peso temporal w(t).
- **Calibrar hiperparâmetros:** limiar τ da SOA e `INVOLVE_MIN` (análise de sensibilidade).
- **Reexecutar validação:** ablação + gols sofridos, xGA, valor de mercado e consistência entre temporadas.

**Cronograma até a entrega final**
- Jun (sem. 1-2): re-rodar runner + normalização por exposição
- Jun (sem. 2): reformular fusão PC×xT + calibrar τ / INVOLVE_MIN
- Jun (sem. 2-3): validação completa (ablação, gols, valor de mercado)
- 18/06: DemoDay — TP4 (apresentação final)
- 25/06: TP5 — artigo científico (modelo SBC)

**Fala (40s):** "Os próximos passos seguem direto do diagnóstico: normalizar o DEI pela exposição de cada jogador à ameaça, tratar os goleiros, e reformular a fusão para o xT voltar a pesar. Em seguida re-rodamos a ablação e a validação contra gols sofridos e valor de mercado. Isso fecha a tempo do DemoDay no dia 18 e do artigo no dia 25."

---

## Resumo dos números (todos reais, extraídos dos checkpoints)
| Item | Valor |
|------|-------|
| Jogos processados | 249 |
| Linhas jogador×jogo | 7.371 |
| Jogadores avaliados | 523 (203 com ≥200 SOAs) |
| Possession chains (com OUT) | ~73.766 |
| Ablação: ρ(DEI_supr, PC-only) | **0,99** |
| Ablação: ρ(DEI_supr, xT-only) | 0,11 |
| Validação: ρ(DEI time, gols sofridos/jogo) | **0,08 (p=0,73), n=20** |

## Figuras (em `results/tp3_figs/`)
- `fig_gk_bias.png` — boxplot do DEI por grupo de posição (goleiros disparados).
- `fig_cb_rank.png` — top 10 zagueiros (sanidade intra-posição).
- `fig_ablacao.png` — heatmap de correlação entre as 5 variantes (achado central).
- `fig_validacao.png` — dispersão DEI do time × gols sofridos por jogo.

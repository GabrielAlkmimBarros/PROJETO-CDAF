# Proposta Metodológica — Artigo Científico
## Efetividade Defensiva Individual no Futebol via xT × Pitch Control

---

## 1. Contexto Definido

| Item | Definição |
|------|-----------|
| **Tipo** | Artigo científico (projeto de faculdade, estilo IC) |
| **Dados de Tracking** | 4 temporadas Premier League + 1 Bundesliga (PFF FC, 30fps) |
| **Dados de Evento** | 4 temporadas PL + 2 Bundesliga (Gradient v2.6) |
| **Liga foco** | Premier League (maior volume de dados) |
| **Biblioteca** | **Gandula** (SALab/UFMG) — já suporta pitch control, sincronização, visualização |
| **Linguagem** | Python |

> [!TIP]
> A Gandula já implementa **pitch control** e **sincronização de tracking com eventos** — isso elimina uma parte significativa do trabalho de infraestrutura e permite focar na contribuição científica.

---

## 2. Título Provisório do Artigo

> **"Pitch-Controlled Expected Threat: Quantifying Individual Defensive Effectiveness Through Spatial Control of Offensive Value in Football"**

Alternativa em PT:
> *"xT Controlado por Pitch Control: Quantificando a Efetividade Defensiva Individual pela Supressão Espacial de Valor Ofensivo no Futebol"*

---

## 3. Formulação do Problema

### 3.1 Pergunta de Pesquisa

> **RQ:** Como quantificar a efetividade defensiva individual no futebol, avaliando a capacidade de cada defensor em suprimir o valor ofensivo (xT) do adversário por meio do controle espacial (pitch control)?

### 3.2 Hipóteses

- **H1:** Defensores mais eficazes mantêm alto pitch control nas zonas de alto xT, reduzindo as oportunidades ofensivas do adversário.
- **H2:** A métrica proposta (PC-xT) correlaciona-se positivamente com indicadores tradicionais de qualidade defensiva (poucos gols sofridos, valor de mercado, avaliação de especialistas).
- **H3:** A métrica captura contribuições defensivas **off-ball** que métricas tradicionais (tackles, interceptions) não registram.

---

## 4. Metodologia Detalhada — Abordagem B (PC-xT)

### 4.1 Visão Geral do Pipeline

```mermaid
flowchart TD
    subgraph DADOS ["① Dados"]
        TR["Tracking Data<br>(PFF FC / S3)<br>30fps, 4 temporadas PL"]
        EV["Event Data<br>(Gradient v2.6)<br>4 temporadas PL"]
    end

    subgraph GANDULA ["② Pré-processamento (Gandula)"]
        SYNC["Sincronização<br>Tracking ↔ Eventos"]
        VEL["Velocidade e<br>Aceleração"]
        COORD["Normalização<br>de coordenadas"]
    end

    subgraph MODELOS ["③ Modelos Base"]
        XT["Modelo xT<br>Cadeia de Markov<br>Grid M×N"]
        PC["Modelo Pitch Control<br>(Gandula built-in)<br>Decomponível por jogador"]
    end

    subgraph FUSAO ["④ Fusão — Contribuição Original"]
        PCXT["Superfície PC-xT<br>xT(x,y) × PC_ataque(x,y,t)"]
        RESP["Responsabilidade<br>Defensiva Individual<br>PC_def_j / Σ PC_def"]
        DEI["<b>DEI — Defensive<br>Effectiveness Index</b>"]
    end

    subgraph VALID ["⑤ Validação"]
        V1["Correlação com<br>valor de mercado"]
        V2["Comparação com<br>métricas tradicionais"]
        V3["Análise por posição<br>e por time"]
        V4["Estudo de caso<br>qualitativo"]
    end

    TR --> SYNC
    EV --> SYNC
    SYNC --> VEL
    SYNC --> COORD
    EV --> XT
    VEL --> PC
    COORD --> PC
    XT --> PCXT
    PC --> PCXT
    PC --> RESP
    PCXT --> DEI
    RESP --> DEI
    DEI --> V1
    DEI --> V2
    DEI --> V3
    DEI --> V4

    style DEI fill:#2d8659,color:#fff,stroke:#1a5c3a,stroke-width:3px
    style FUSAO fill:#1a3a2d,color:#ccc
```

### 4.2 Etapa ① — Dados

**Tracking (PFF FC via Gandula):**
- 30 fps, posições (x,y) de todos os 22 jogadores + bola
- 4 temporadas PL ≈ ~1520 jogos ≈ ~137 milhões de frames
- Gandula carrega via S3 e converte para DataFrames

**Evento (Gradient v2.6):**
- Passes, dribles, chutes, tackles, interceptions, etc.
- Coordenadas de início e fim
- Timestamp sincronizável com tracking

**Nota sobre volume:** Considerar trabalhar com uma amostra representativa (ex: 1 temporada completa) para desenvolvimento e validação, e depois expandir para as 4 temporadas na análise final.

### 4.3 Etapa ② — Pré-processamento (Gandula)

```python
# Pseudocódigo conceitual
from gandula import tracking, events, pitch_control

# Carregar e sincronizar
match_tracking = tracking.load_from_s3(match_id)
match_events = events.load_local(match_id)
synced_data = gandula.sync(match_tracking, match_events)

# Calcular velocidades
synced_data = tracking.add_velocity(synced_data)
synced_data = tracking.add_acceleration(synced_data)
```

### 4.4 Etapa ③ — Modelos Base

#### 4.4.1 Expected Threat (xT)

O modelo xT de Karun Singh divide o campo em um grid M×N e calcula o valor de ameaça de cada zona via cadeia de Markov iterativa:

```
xT(x,y) = s(x,y) × g(x,y) + m(x,y) × Σ_{z} T(x,y → z) × xT(z)
```

Onde:
- `s(x,y)` = probabilidade de chutar da zona (x,y)
- `g(x,y)` = probabilidade do chute ser gol (xG)
- `m(x,y)` = probabilidade de mover a bola (= 1 - s)
- `T(x,y → z)` = probabilidade de transição para zona z

**Implementação:**
- Calcular a partir dos dados de evento da PL (passes, dribles, chutes)
- Grid sugerido: **16×12** (padrão da literatura) ou **12×8** (mais robusto com menos dados)
- Convergência iterativa (~40-50 iterações)
- Output: matriz de valores xT por zona

**Para cada ação ofensiva do adversário:**
```
ΔxT(e) = xT(zona_destino) - xT(zona_origem)
```

#### 4.4.2 Pitch Control (via Gandula)

O pitch control modela a probabilidade de cada time controlar cada ponto do campo, dado as posições e velocidades de todos os jogadores:

```
PC(x,y,t) ∈ [0,1]   para o time defensor
```

**Propriedade crucial:** O pitch control é **decomponível por jogador**:
```
PC_total_def(x,y,t) = f(PC_def_1, PC_def_2, ..., PC_def_11)
```

Cada defensor j tem uma "influência" individual `I_j(x,y,t)` que contribui para o PC total. Isso vem do modelo de campo de influência (influence field) baseado em:
- Posição do jogador
- Velocidade e direção do movimento
- Distância ao ponto (x,y)
- Tempo para alcançar o ponto

### 4.5 Etapa ④ — Fusão (Contribuição Original)

#### 4.5.1 Superfície PC-xT

Para cada frame t de tracking, criamos a superfície de **ameaça controlada pelo ataque**:

```
PC_xT_atk(x,y,t) = xT(x,y) × PC_ataque(x,y,t)
```

**Interpretação:**
- Valores altos → zona valiosa ofensivamente E controlada pelo ataque
- Valores baixos → zona pouco valiosa OU controlada pela defesa
- Integrar sobre o campo inteiro dá a "ameaça total controlada pelo ataque" naquele instante

#### 4.5.2 Evolução temporal do PC-xT

A cada transição de frame, a superfície PC-xT muda conforme jogadores se movem:

```
ΔPC_xT(t) = Σ_{x,y} [PC_xT_atk(x,y,t+1) - PC_xT_atk(x,y,t)]
```

- **ΔPC_xT > 0** → A ameaça controlada pelo ataque AUMENTOU (defesa piorou)
- **ΔPC_xT < 0** → A ameaça controlada pelo ataque DIMINUIU (defesa melhorou)

#### 4.5.3 Atribuição Individual — Responsabilidade Defensiva

Para atribuir o ΔPC_xT a cada defensor individual, usamos a contribuição relativa de cada um ao pitch control na zona relevante:

```
Resp_j(x,y,t) = I_j(x,y,t) / Σ_k I_k(x,y,t)    para k ∈ defensores
```

Onde `I_j` é a influência individual do defensor j.

#### 4.5.4 Métrica DEI — Defensive Effectiveness Index

```
DEI_j(t) = - Σ_{x,y} ΔPC_xT_atk(x,y,t) × Resp_j(x,y,t)
```

**Interpretação:**
- **DEI > 0** → O defensor REDUZIU a ameaça controlada pelo ataque (bom)
- **DEI < 0** → O defensor PERMITIU que a ameaça controlada pelo ataque crescesse (ruim)

**Agregações úteis:**
```
DEI_j(jogo)     = Σ_t DEI_j(t)           # total no jogo
DEI_j(temporada)= Σ_jogos DEI_j(jogo)    # total na temporada
DEI_j(por_min)  = DEI_j(jogo) / minutos   # normalizado por tempo
```

#### 4.5.5 Variante baseada em Eventos (complementar)

Além da métrica contínua (frame-a-frame), podemos calcular uma versão discreta baseada nos eventos do adversário:

```
DEI_event_j(e) = xT_adversário(e) × (1 - PC_def_j(loc(e), t(e)))
```

Para cada ação ofensiva do adversário `e`:
- Se o defensor j tinha alto PC na zona → `(1 - PC)` baixo → crédito baixo (a ação passou apesar do controle, mas o defensor estava lá)
- Se o defensor j tinha baixo PC → `(1 - PC)` alto → penalidade alta (ele não estava controlando)

---

## 5. Detalhamento da Validação

### 5.1 Validação Quantitativa

| Validação | Método | Expectativa |
|-----------|--------|-------------|
| **Valor de mercado** | Correlação de Pearson/Spearman entre DEI agregado e valor no Transfermarkt | r > 0.3 (como DAxT e DEFCON) |
| **Gols sofridos** | Correlação entre DEI médio do time e gols sofridos/jogo | Correlação negativa |
| **Métricas tradicionais** | Comparação com tackles, interceptions, PPDA | DEI captura mais variância |
| **Consistência temporal** | Correlação DEI entre temporadas para o mesmo jogador | Estabilidade razoável |
| **Por posição** | Análise separada para CB, FB, CDM, CM | Padrões distintos esperados |

### 5.2 Validação Qualitativa

- **Estudo de caso**: Escolher 3-5 jogadores com perfis defensivos distintos (ex: Van Dijk vs. Trent Alexander-Arnold vs. Kanté) e mostrar como o DEI captura suas diferenças
- **Visualização**: Heatmaps de DEI sobrepostos no campo, mostrando onde cada defensor mais contribui
- **Comparação com highlights**: Para jogos específicos, comparar DEI alto/baixo com lances defensivos relevantes

### 5.3 Baselines para Comparação

| Baseline | Descrição |
|----------|-----------|
| **Tackles + Interceptions / 90min** | Métrica tradicional mais comum |
| **PPDA** (Passes Per Defensive Action) | Métrica de pressing do time |
| **DAxT-like** (sem pitch control) | Ablation: só xT do adversário, sem PC |
| **PC-only** (sem xT) | Ablation: só pitch control médio, sem ponderar por xT |

> [!IMPORTANT]
> As ablações (**DAxT-like** e **PC-only**) são essenciais para demonstrar que a **fusão** xT × PC é melhor que cada componente isolado. Isso é a evidência central do artigo.

---

## 6. Estrutura Sugerida do Artigo

```
1. Introduction
   - Importância da avaliação defensiva
   - Limitações das métricas atuais
   - Contribuição: fusão xT + Pitch Control

2. Related Work
   - Métricas ofensivas: xG, xT, VAEP, EPV
   - Avaliação defensiva: DAxT, DEFCON, CDHMM
   - Pitch Control: Spearman, Fernández-Bornn
   - Gap: nenhum trabalho cruza xT com PC para defesa

3. Methodology
   3.1 Data Description
   3.2 Expected Threat Model
   3.3 Pitch Control Model
   3.4 PC-xT Surface
   3.5 Individual Attribution (DEI)

4. Experimental Setup
   4.1 Dataset and preprocessing
   4.2 Baselines
   4.3 Evaluation metrics

5. Results
   5.1 Correlation with market value
   5.2 Correlation with defensive outcomes
   5.3 Ablation study (xT-only vs PC-only vs PC-xT)
   5.4 Analysis by position
   5.5 Case studies

6. Discussion
   - Interpretação dos resultados
   - Limitações
   - Comparação com DAxT e DEFCON

7. Conclusion
   - Contribuições
   - Trabalho futuro
```

---

## 7. Análises Potenciais Interessantes (para enriquecer o artigo)

### 7.1 Heatmap de DEI por Zona
Mostrar **onde** no campo cada defensor mais contribui para suprimir ameaça. Exemplo:
- Zagueiros centrais → alta contribuição na zona central defensiva
- Laterais → contribuição nas faixas laterais
- Volantes → contribuição no meio-campo

### 7.2 Temporal DEI — Timeline de um Jogo
Gráfico de DEI acumulado ao longo do jogo, mostrando momentos de alta/baixa efetividade defensiva. Pode revelar:
- Momentos de fadiga
- Impacto de substituições
- Reação a gols sofridos

### 7.3 DEI por Fase de Jogo
Comparar DEI durante:
- Defesa posicionada vs. transição defensiva
- Primeira metade vs. segunda metade
- Quando o time está ganhando vs. perdendo

### 7.4 Ranking de Defensores da PL
Criar ranking por temporada e verificar se os nomes "fazem sentido" para especialistas.

### 7.5 Pares Defensivos
Inspirado no artigo de Player Chemistry: quais pares de zagueiros juntos geram o maior DEI combinado?

---

## 8. Cronograma Sugerido

| Fase | Atividade | Duração Estimada |
|------|-----------|------------------|
| **1** | Implementação do modelo xT a partir dos dados de evento | 1-2 semanas |
| **2** | Integração com pitch control (Gandula) e sincronização | 1-2 semanas |
| **3** | Implementação da superfície PC-xT e métrica DEI | 2 semanas |
| **4** | Validação quantitativa (correlações, ablações) | 2 semanas |
| **5** | Análises qualitativas e visualizações | 1-2 semanas |
| **6** | Escrita do artigo | 2-3 semanas |
| **Total** | | **~10-13 semanas** |

---

## 9. Questões de Design Restantes

> [!WARNING]
> Algumas decisões técnicas que podemos resolver durante a implementação:

1. **Resolução do grid xT**: 16×12 (padrão) ou testar outras resoluções?
2. **Granularidade temporal do DEI**: Frame-a-frame (30fps) ou amostrado (ex: 1fps, 5fps)? Frame-a-frame é mais preciso mas computacionalmente pesado com 4 temporadas.
3. **Modelo de pitch control específico**: Qual implementação a Gandula usa? (Spearman? Fernández-Bornn? Outro?)
4. **Normalização do DEI**: Por minutos jogados? Por posse adversária? Ambos?
5. **Escopo temporal**: Começar com 1 temporada para desenvolvimento, depois expandir?

Essas decisões podem ser tomadas iterativamente durante a implementação.

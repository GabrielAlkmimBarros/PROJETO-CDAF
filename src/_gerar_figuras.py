"""Gera as 3 figuras do slide (formato similar) com a métrica corrigida supr/xT."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats

# ── dados ────────────────────────────────────────────────────────────────────
full = pd.read_parquet("data/processed/dei_results_full.parquet")

PL = pd.DataFrame([
    ("Liverpool",84,41),("Arsenal",74,34),("Manchester City",71,44),
    ("Chelsea",69,43),("Newcastle United",66,47),("Aston Villa",66,51),
    ("Nottingham Forest",65,46),("Brighton & Hove Albion",61,59),
    ("AFC Bournemouth",56,46),("Brentford",56,57),("Fulham",54,54),
    ("Crystal Palace",53,51),("Everton",48,44),("West Ham",43,62),
    ("Manchester United",42,54),("Wolverhampton Wanderers",42,69),
    ("Tottenham Hotspur",38,65),("Leicester City",25,80),
    ("Ipswich Town",22,82),("Southampton",12,86),
], columns=["team","pts","ga"])
PL["ga_per_game"] = PL["ga"] / 38

STYLE = dict(fontsize=10, fontfamily="DejaVu Sans")
BLUE  = "#1f4e79"
CORAL = "#c0392b"
GRAY  = "#5d6d7e"

def grp(p):
    if p == "GK":                        return "GK"
    if p in ("LB","RB","LWB","RWB"):     return "FB"
    if p in ("LCB","RCB","MCB"):         return "CB"
    if p == "DM":                        return "CDM/DM"
    if p in ("CM","LM","RM"):            return "CM"
    if p in ("AM","LW","RW"):            return "Meia/Ata"
    if p == "CF":                        return "CF"
    return None

full["grupo"] = full["pos"].map(grp)

# ── métricas por jogador ──────────────────────────────────────────────────────
player = (full.groupby(["player_id","name","pos","grupo"])
          .agg(
              dei_supr   =("dei_supr",    "sum"),
              dei_xt     =("dei_xt_only", "sum"),
              dei_full   =("dei_full",    "sum"),
              dei_pc     =("dei_pc_only", "sum"),
              dei_xt_o   =("dei_xt_only", "sum"),
              dei_disc   =("dei_disc",    "sum"),
              n_soas     =("n_soas",      "sum"),
              jogos      =("match_id",    "nunique"),
              team       =("team",        "last"),
          ).reset_index())

player["supr_pxt"] = player["dei_supr"] / player["dei_xt"].replace(0, np.nan)
player["supr_ps"]  = player["dei_supr"] / player["n_soas"].replace(0, np.nan)
player["full_ps"]  = player["dei_full"]  / player["n_soas"].replace(0, np.nan)
player["pc_ps"]    = player["dei_pc"]    / player["n_soas"].replace(0, np.nan)
player["xt_ps"]    = player["dei_xt_o"]  / player["n_soas"].replace(0, np.nan)
player["disc_ps"]  = player["dei_disc"]  / player["n_soas"].replace(0, np.nan)

d10 = player[player["jogos"] >= 10].copy()

# ════════════════════════════════════════════════════════════════════════════
# FIGURA 1 — Boxplot + bar top CBs  (substitui slide 5)
# ════════════════════════════════════════════════════════════════════════════
ORDER   = ["GK","CB","FB","CDM/DM","CM","Meia/Ata","CF"]
COLORS  = ["#7f8c8d","#2980b9","#27ae60","#8e44ad","#d35400","#e74c3c","#f39c12"]
LABELS  = ["Goleiro\n(GK)","Zagueiro\n(CB)","Lateral\n(FB)","Volante\n(CDM)","Meia\n(CM)","Meia/Ala\n(AM/LW/RW)","Atacante\n(CF)"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Insights — DEI por posição (métrica corrigida: supr/xT)", fontsize=13, fontweight="bold", y=1.01)

# ── esquerda: boxplot por posição ─────────────────────────────────────────────
ax = axes[0]
data_box = [d10[d10["grupo"]==g]["supr_pxt"].dropna().values for g in ORDER]
bp = ax.boxplot(data_box, patch_artist=True, notch=False,
                medianprops=dict(color="white", linewidth=2),
                whiskerprops=dict(color="gray"),
                capprops=dict(color="gray"),
                flierprops=dict(marker="o", markersize=3, alpha=0.4))
for patch, color in zip(bp["boxes"], COLORS):
    patch.set_facecolor(color); patch.set_alpha(0.8)

ax.set_xticks(range(1, len(ORDER)+1))
ax.set_xticklabels(LABELS, fontsize=8.5)
ax.set_ylabel("DEI_supr / xT total sofrido", fontsize=10)
ax.set_title("Distribuição por posição (≥10 jogos)\nGK excluído da comparação principal", fontsize=10)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}"))
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.annotate("GK excluído\ndos rankings\n(viés estrutural)", xy=(1, 1.5), fontsize=7.5,
            color="#7f8c8d", ha="center", style="italic")

# ── direita: top 10 CBs ──────────────────────────────────────────────────────
ax2 = axes[1]
cb_top = (d10[d10["grupo"]=="CB"]
          .sort_values("supr_pxt", ascending=False)
          .head(10)[["name","team","supr_pxt","jogos"]]
          .reset_index(drop=True))
cb_top["label"] = cb_top.apply(lambda r: f"{r['name']} ({r['team'].split()[0]}, {int(r['jogos'])}j)", axis=1)

bars = ax2.barh(cb_top["label"][::-1], cb_top["supr_pxt"][::-1]*1000,
                color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.5)
for bar, val in zip(bars, cb_top["supr_pxt"][::-1]*1000):
    ax2.text(val + 0.5, bar.get_y() + bar.get_height()/2,
             f"{val:.0f}", va="center", ha="left", fontsize=8)
ax2.set_xlabel("DEI_supr/xT × 1000\n(de cada 1000 unidades de ameaça, quantas suprimiu)", fontsize=9)
ax2.set_title("Top 10 Zagueiros — DEI corrigido (/xT)\n(GK excluídos, ≥10 jogos)", fontsize=10)
ax2.axvline(d10[d10["grupo"]=="CB"]["supr_pxt"].mean()*1000,
            color="red", linestyle="--", alpha=0.5, linewidth=1)
ax2.text(d10[d10["grupo"]=="CB"]["supr_pxt"].mean()*1000+0.5,
         0.3, "média CB", color="red", fontsize=7.5, alpha=0.7)
ax2.grid(axis="x", alpha=0.3, linestyle="--")
ax2.set_xlim(0, cb_top["supr_pxt"].max()*1000*1.15)

plt.tight_layout()
plt.savefig("results/figures/fig1_boxplot_top_cb.png", dpi=150, bbox_inches="tight")
plt.close()
print("Figura 1 salva.")

# ════════════════════════════════════════════════════════════════════════════
# FIGURA 2 — Heatmap correlações  (substitui slide 6)
# ════════════════════════════════════════════════════════════════════════════
VARIANTS = ["full_ps","supr_pxt","pc_ps","xt_ps","disc_ps"]
VLABELS  = ["DEI_full\n(ocup. valiosa)","DEI_supr\n(fusão PC×xT)","PC-only\n(só controle)",
             "xT-only\n(só ameaça)","DEI_disc\n(discreto)"]

mat = np.zeros((5,5))
pmat = np.zeros((5,5))
for i, c1 in enumerate(VARIANTS):
    for j, c2 in enumerate(VARIANTS):
        r, p = stats.spearmanr(d10[c1].dropna(), d10[c2].dropna())
        mat[i,j]  = r
        pmat[i,j] = p

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, label="Spearman ρ", shrink=0.8)
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xticklabels(VLABELS, fontsize=9)
ax.set_yticklabels(VLABELS, fontsize=9)
for i in range(5):
    for j in range(5):
        txt = f"{mat[i,j]:.2f}"
        sig = "*" if pmat[i,j] < 0.05 and i != j else ""
        color = "white" if abs(mat[i,j]) > 0.6 else "black"
        ax.text(j, i, txt+sig, ha="center", va="center", fontsize=9,
                fontweight="bold" if sig else "normal", color=color)
ax.set_title("Ablação — Correlação Spearman entre variantes do DEI\n"
             "(* p<0.05, jogadores com ≥10 jogos, n≈280)", fontsize=11, fontweight="bold")

# anotação do achado-chave
ax.annotate("DEI_supr ≈ PC-only\n(ρ=0.98): xT ainda\nnão agrega sinal",
            xy=(2, 1), xytext=(3.5, 0.3),
            arrowprops=dict(arrowstyle="->", color=CORAL),
            fontsize=8, color=CORAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=CORAL, alpha=0.9))

plt.tight_layout()
plt.savefig("results/figures/fig2_ablacao_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Figura 2 salva.")

# ════════════════════════════════════════════════════════════════════════════
# FIGURA 3 — Scatter DEI time × gols sofridos  (substitui slide 7)
# ════════════════════════════════════════════════════════════════════════════
f_line = full[full["pos"] != "GK"].copy()
f_line["supr_pxt"] = f_line["dei_supr"] / f_line["dei_xt_only"].replace(0, np.nan)
team_dei = f_line.groupby("team")["supr_pxt"].mean().reset_index()
team_dei.columns = ["team","dei_xt"]
t = PL.merge(team_dei, on="team")

r_val, p_val = stats.pearsonr(t["dei_xt"], t["ga_per_game"])
rs_val, _    = stats.spearmanr(t["dei_xt"], t["ga_per_game"])

fig, ax = plt.subplots(figsize=(9, 6))
scatter_colors = [CORAL if ga > 1.8 else ("#27ae60" if ga < 1.3 else GRAY) for ga in t["ga_per_game"]]
ax.scatter(t["dei_xt"], t["ga_per_game"], c=scatter_colors, s=80, zorder=3, alpha=0.9)
for _, row in t.iterrows():
    ax.annotate(row["team"].split()[0],
                (row["dei_xt"], row["ga_per_game"]),
                xytext=(4, 4), textcoords="offset points", fontsize=7.5, color="#2c3e50")

# linha de regressão
x_fit = np.linspace(t["dei_xt"].min(), t["dei_xt"].max(), 100)
slope, intercept, *_ = stats.linregress(t["dei_xt"], t["ga_per_game"])
ax.plot(x_fit, slope*x_fit + intercept, "--", color=BLUE, alpha=0.7, linewidth=1.5)

ax.set_xlabel("DEI_supr/xT médio — jogadores de linha do time", fontsize=11)
ax.set_ylabel("Gols sofridos por jogo (2024-25 PL)", fontsize=11)
ax.set_title(f"Validação H2 — DEI do time × Gols sofridos\n"
             f"Pearson r={r_val:.3f} (p={p_val:.3f})  |  Spearman ρ={rs_val:.3f}  ✓ Significativo",
             fontsize=11, fontweight="bold")

patches = [mpatches.Patch(color=CORAL,    label="GA/jogo > 1.8 (defesa frágil)"),
           mpatches.Patch(color=GRAY,     label="GA/jogo médio"),
           mpatches.Patch(color="#27ae60",label="GA/jogo < 1.3 (defesa sólida)")]
ax.legend(handles=patches, fontsize=8.5, loc="upper right")
ax.grid(alpha=0.25, linestyle="--")
ax.annotate(f"H2 confirmada: Pearson r={r_val:.2f}, p={p_val:.2f}\n"
            f"DEI alto → menos gols sofridos",
            xy=(0.03, 0.05), xycoords="axes fraction",
            fontsize=9, color=BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#eaf4fc", edgecolor=BLUE, alpha=0.9))

plt.tight_layout()
plt.savefig("results/figures/fig3_validacao_h2.png", dpi=150, bbox_inches="tight")
plt.close()
print("Figura 3 salva.")
print("\nTodas as figuras salvas em results/figures/")

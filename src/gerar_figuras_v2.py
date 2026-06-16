#!/usr/bin/env python3
"""gerar_figuras_v2.py — Figuras do artigo DEI v2 (temporada PL 2024-25).

Figuras geradas em results/figures_v2/:
  fig1_posicional.png   — boxplot dei_cont_per_sec por grupo posicional
  fig2_top_jogadores.png — top 15 jogadores (dei_cont e dei_disc_v2)
  fig3_spearman.png     — heatmap Spearman entre métricas _per_sec
  fig4_split_half.png   — confiabilidade split-half por métrica
  fig5_validacao.png    — scatter DEI de equipe × gols sofridos

Execute:
    python src/gerar_figuras_v2.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr

# ── caminhos ──────────────────────────────────────────────────────────────────
OUTDIR      = Path("results/figures_v2")
SEASON_FILE = Path("data/processed/dei_v2_season.parquet")
PER_SOA_DIR = Path("results/dei_per_soa")

OUTDIR.mkdir(parents=True, exist_ok=True)

# ── paleta ───────────────────────────────────────────────────────────────────
BLUE   = "#1f4e79"
CORAL  = "#c0392b"
GREEN  = "#1a7a4a"
GRAY   = "#5d6d7e"
GOLD   = "#d4a017"

POS_COLORS = {
    "GK": "#7f8c8d",
    "CB": "#2980b9",
    "FB": "#27ae60",
    "DM": "#8e44ad",
    "CM": "#d35400",
    "AM": "#e74c3c",
    "W":  "#e67e22",
    "CF": "#f39c12",
}

POS_LABELS = {
    "GK": "Goleiro (GK)",
    "CB": "Zagueiro (CB)",
    "FB": "Lateral (FB)",
    "DM": "Volante (DM)",
    "CM": "Meia (CM)",
    "AM": "Meia-atacante (AM)",
    "W":  "Ala (W)",
    "CF": "Atacante (CF)",
}

METRICS_MAIN = [
    "dei_cont", "dei_zone", "dei_supr_g2",
    "dei_full_top", "dei_pc_only", "dei_xt_only", "dei_disc_v2",
]
METRIC_LABELS = {
    "dei_cont":     "dei_cont\n(fluxo)",
    "dei_zone":     "dei_zone\n(fusão local)",
    "dei_supr_g2":  "dei_supr_g2\n(contrafact. xt²)",
    "dei_full_top": "dei_full_top\n(espaço valioso)",
    "dei_pc_only":  "dei_pc_only\n(controle puro)",
    "dei_xt_only":  "dei_xt_only\n(ameaça pura)",
    "dei_disc_v2":  "dei_disc_v2\n(discreto)",
}

# ── dados ─────────────────────────────────────────────────────────────────────
MIN_GAMES = 13   # mantém apenas jogadores com mais de 13 jogos (>13)

season   = pd.read_parquet(SEASON_FILE)
season   = season[season["jogos"] > MIN_GAMES].copy()
outfield = season[season["pos_group"] != "GK"].copy()
print(f"Filtro: jogos > {MIN_GAMES}  =>  {len(season)} jogadores "
      f"(linha={len(outfield)}, GK={len(season)-len(outfield)})")

# standings PL 2024-25
PL_STANDINGS = pd.DataFrame([
    ("Liverpool",           84, 41),
    ("Arsenal",             74, 34),
    ("Manchester City",     71, 44),
    ("Chelsea",             69, 43),
    ("Newcastle United",    66, 47),
    ("Aston Villa",         66, 51),
    ("Nottingham Forest",   65, 46),
    ("Brighton & Hove Albion", 61, 59),
    ("AFC Bournemouth",     56, 46),
    ("Brentford",           56, 57),
    ("Fulham",              54, 54),
    ("Crystal Palace",      53, 51),
    ("Everton",             48, 44),
    ("West Ham",            43, 62),
    ("Manchester United",   42, 54),
    ("Wolverhampton Wanderers", 42, 69),
    ("Tottenham Hotspur",   38, 65),
    ("Leicester City",      25, 80),
    ("Ipswich Town",        22, 82),
    ("Southampton",         12, 86),
], columns=["team", "pts", "ga"])
PL_STANDINGS["ga_per_game"] = PL_STANDINGS["ga"] / 38


# ════════════════════════════════════════════════════════════════════════════
# FIG 1 — Boxplot dei_cont_per_sec por grupo posicional
# ════════════════════════════════════════════════════════════════════════════
def fig1_posicional():
    ORDER = ["GK", "CB", "FB", "DM", "CM", "AM", "W", "CF"]
    present = [g for g in ORDER if g in season["pos_group"].values]

    fig, ax = plt.subplots(figsize=(11, 6))

    data_box  = [season[season["pos_group"] == g]["dei_cont_per_sec"].dropna().values
                 for g in present]
    colors    = [POS_COLORS[g] for g in present]
    labels    = [POS_LABELS[g] for g in present]

    bp = ax.boxplot(
        data_box, patch_artist=True, notch=False,
        medianprops=dict(color="white", linewidth=2.5),
        whiskerprops=dict(color="#aaa"),
        capprops=dict(color="#aaa"),
        flierprops=dict(marker="o", markersize=2.5, alpha=0.3),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_xticks(range(1, len(present) + 1))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("dei_cont por segundo de SOA", fontsize=11)
    ax.set_title(
        f"DEI_cont por grupo posicional — PL 2024-25 (377 jogos, jogadores com >{MIN_GAMES} jogos)\n"
        "Menos negativo = melhor contenção de ameaça",
        fontsize=11, fontweight="bold",
    )
    ax.axhline(0, color="#333", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # anotação CMs
    cm_med = season[season["pos_group"] == "CM"]["dei_cont_per_sec"].median()
    fb_med = season[season["pos_group"] == "FB"]["dei_cont_per_sec"].median()
    ax.annotate(
        f"CM mediana\n{cm_med:+.4f}",
        xy=(present.index("CM") + 1, cm_med),
        xytext=(present.index("CM") + 1.6, cm_med + 0.002),
        arrowprops=dict(arrowstyle="->", color=CORAL),
        fontsize=8, color=CORAL, fontweight="bold",
    )

    n_by_group = season.groupby("pos_group").size()
    for i, g in enumerate(present):
        n = n_by_group.get(g, 0)
        ax.text(i + 1, ax.get_ylim()[0] * 0.98, f"n={n}",
                ha="center", va="bottom", fontsize=7.5, color="#555")

    plt.tight_layout()
    out = OUTDIR / "fig1_posicional.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Salvo: {out}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 2 — Top 15 jogadores: dei_cont e dei_disc_v2 (lado a lado)
# ════════════════════════════════════════════════════════════════════════════
def fig2_top_jogadores():
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"Top 15 jogadores de linha — PL 2024-25 (>{MIN_GAMES} jogos)",
                 fontsize=13, fontweight="bold")

    def _barh(ax, df, col, title, color_map, xlabel):
        top = df.nlargest(15, col)[["name", "pos_group", "pos", "n_soas", col]].reset_index(drop=True)
        top = top.iloc[::-1].reset_index(drop=True)  # reversed for barh
        colors = [color_map.get(g, GRAY) for g in top["pos_group"]]
        bars = ax.barh(range(len(top)), top[col], color=colors, alpha=0.85,
                       edgecolor="white", linewidth=0.5)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(
            [f"{r['name']} ({r['pos']}, {int(r['n_soas'])} SOAs)" for _, r in top.iterrows()],
            fontsize=8.5,
        )
        # value labels
        xmax = top[col].max()
        for bar, val in zip(bars, top[col]):
            ax.text(val + xmax * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:+.5f}", va="center", ha="left", fontsize=7.5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        ax.set_xlim(right=xmax * 1.22)

    _barh(axes[0], outfield, "dei_cont_per_sec",
          "dei_cont / segundo\n(menos negativo = melhor)", POS_COLORS,
          "dei_cont por segundo de SOA")

    _barh(axes[1], outfield, "dei_disc_v2_per_sec",
          "dei_disc_v2 / segundo\n(cobertura no momento do evento)", POS_COLORS,
          "dei_disc_v2 por segundo de SOA")

    # legenda posicional
    patches = [mpatches.Patch(color=POS_COLORS[g], label=POS_LABELS[g])
               for g in ["CB", "FB", "DM", "CM", "AM", "W", "CF"]]
    fig.legend(handles=patches, loc="lower center", ncol=7, fontsize=8,
               bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout()
    out = OUTDIR / "fig2_top_jogadores.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Salvo: {out}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 3 — Heatmap Spearman entre métricas _per_sec (jogadores de linha)
# ════════════════════════════════════════════════════════════════════════════
def fig3_spearman():
    cols = [f"{m}_per_sec" for m in METRICS_MAIN]
    vals = outfield[cols].dropna().values.T
    n    = len(METRICS_MAIN)

    mat = np.eye(n)
    pmat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                r, p = spearmanr(vals[i], vals[j])
                mat[i, j]  = r
                pmat[i, j] = p

    fig, ax = plt.subplots(figsize=(9, 8))
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    im   = ax.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
    plt.colorbar(im, ax=ax, label="Spearman ρ", shrink=0.8)

    tick_labels = [METRIC_LABELS[m] for m in METRICS_MAIN]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(tick_labels, fontsize=8.5, rotation=0, ha="center")
    ax.set_yticklabels(tick_labels, fontsize=8.5)

    for i in range(n):
        for j in range(n):
            sig   = "*" if (pmat[i, j] < 0.05 and i != j) else ""
            color = "white" if abs(mat[i, j]) > 0.55 else "black"
            ax.text(j, i, f"{mat[i,j]:.2f}{sig}",
                    ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if sig else "normal", color=color)

    ax.set_title(
        "Correlação Spearman entre variantes do DEI (_per_sec)\n"
        f"Jogadores de linha, >{MIN_GAMES} jogos  (* p < 0.05)",
        fontsize=11, fontweight="bold",
    )

    plt.tight_layout()
    out = OUTDIR / "fig3_spearman.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Salvo: {out}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 4 — Split-half reliability (100 splits)
# ════════════════════════════════════════════════════════════════════════════
def fig4_split_half(n_splits=100, min_chains=10, seed=42):
    all_files = sorted(PER_SOA_DIR.glob("*.parquet"))
    per_soa   = pd.concat([pd.read_parquet(f) for f in all_files], ignore_index=True)

    METRICS_ALL = [
        "dei_cont", "dei_credit", "dei_debit", "dei_zone", "dei_supr",
        "dei_supr_g2", "dei_full", "dei_full_top",
        "dei_pc_only", "dei_xt_only", "dei_disc_v2",
    ]

    rng = np.random.default_rng(seed)
    player_chains = per_soa.groupby("player_id")["chain_id"].nunique()
    eligible = player_chains[player_chains >= min_chains].index
    sub = per_soa[per_soa["player_id"].isin(eligible)]

    results = {m: [] for m in METRICS_ALL}
    for _ in range(n_splits):
        rows_A, rows_B = [], []
        for pid, grp in sub.groupby("player_id"):
            chains = grp["chain_id"].unique().copy()
            rng.shuffle(chains)
            half  = len(chains) // 2
            mask_A = grp["chain_id"].isin(chains[:half])
            rows_A.append(grp[mask_A][["player_id"] + METRICS_ALL])
            rows_B.append(grp[~mask_A][["player_id"] + METRICS_ALL])
        agg_A = pd.concat(rows_A).groupby("player_id")[METRICS_ALL].sum()
        agg_B = pd.concat(rows_B).groupby("player_id")[METRICS_ALL].sum()
        common = agg_A.index.intersection(agg_B.index)
        for m in METRICS_ALL:
            mask = np.isfinite(agg_A.loc[common, m]) & np.isfinite(agg_B.loc[common, m])
            if mask.sum() >= 3:
                results[m].append(float(spearmanr(
                    agg_A.loc[common, m][mask], agg_B.loc[common, m][mask]).statistic))

    means = [np.mean(results[m]) for m in METRICS_ALL]
    stds  = [np.std(results[m])  for m in METRICS_ALL]
    order = np.argsort(means)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    x      = np.arange(len(METRICS_ALL))
    colors = [GREEN if means[i] >= 0.70 else CORAL for i in order]
    bars   = ax.bar(x, [means[i] for i in order], yerr=[stds[i] for i in order],
                    color=colors, alpha=0.85, capsize=4, edgecolor="white")

    ax.axhline(0.70, color=CORAL, linewidth=1.5, linestyle="--", label="limiar ρ=0.70")
    ax.axhline(0.90, color=GREEN, linewidth=1.0, linestyle=":", alpha=0.6, label="ρ=0.90")
    ax.set_xticks(x)
    ax.set_xticklabels([METRICS_ALL[i].replace("dei_", "") for i in order], fontsize=9)
    ax.set_ylabel("Spearman ρ médio (100 splits)", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Confiabilidade split-half por métrica DEI v2\n"
        f"({n_splits} splits, min {min_chains} chains/jogador, {len(eligible)} jogadores elegíveis)",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    for bar, i in zip(bars, order):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + stds[i] + 0.01,
                f"{means[i]:.3f}", ha="center", va="bottom", fontsize=8)

    pass_n = sum(1 for m in means if m >= 0.70)
    ax.text(0.02, 0.04, f"{pass_n}/{len(METRICS_ALL)} métricas ≥ 0.70",
            transform=ax.transAxes, fontsize=9, color=GREEN, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GREEN, alpha=0.8))

    plt.tight_layout()
    out = OUTDIR / "fig4_split_half.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Salvo: {out}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 5 — Scatter DEI de equipe × gols sofridos (20 equipes)
# ════════════════════════════════════════════════════════════════════════════
def fig5_validacao():
    import json
    from scipy.stats import pearsonr

    # team name from season (def_team column in per_soa)
    all_files = sorted(PER_SOA_DIR.glob("*.parquet"))
    per_soa   = pd.concat(
        [pd.read_parquet(f, columns=["match_id", "def_team", "dei_cont", "dei_supr_g2"])
         for f in all_files],
        ignore_index=True,
    )

    # team DEI: median dei_cont per chain
    chain_sum = per_soa.groupby(["def_team", "match_id"])[["dei_cont", "dei_supr_g2"]].mean().reset_index()
    team_dei  = chain_sum.groupby("def_team")[["dei_cont", "dei_supr_g2"]].median().reset_index()
    team_dei.columns = ["team", "dei_cont_med", "dei_supr_g2_med"]

    merged = PL_STANDINGS.merge(team_dei, on="team", how="inner")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Validação de desfecho — DEI de equipe × Gols sofridos/jogo (PL 2024-25)",
                 fontsize=12, fontweight="bold")

    short = {
        "Liverpool": "LIV", "Arsenal": "ARS", "Manchester City": "MCI",
        "Chelsea": "CHE", "Newcastle United": "NEW", "Aston Villa": "AVL",
        "Nottingham Forest": "NFO", "Brighton & Hove Albion": "BHA",
        "AFC Bournemouth": "BOU", "Brentford": "BRE", "Fulham": "FUL",
        "Crystal Palace": "CRY", "Everton": "EVE", "West Ham": "WHU",
        "Manchester United": "MUN", "Wolverhampton Wanderers": "WOL",
        "Tottenham Hotspur": "TOT", "Leicester City": "LEI",
        "Ipswich Town": "IPS", "Southampton": "SOU",
    }

    def _scatter(ax, x_col, xlabel, title):
        x = merged[x_col].values
        y = merged["ga_per_game"].values
        pt_colors = [CORAL if ga > 1.8 else (GREEN if ga < 1.3 else GRAY)
                     for ga in y]
        ax.scatter(x, y, c=pt_colors, s=70, zorder=3, alpha=0.9)
        for _, row in merged.iterrows():
            ax.annotate(short.get(row["team"], row["team"][:3].upper()),
                        (row[x_col], row["ga_per_game"]),
                        xytext=(4, 4), textcoords="offset points", fontsize=7.5)
        # regressão
        xf = np.linspace(x.min(), x.max(), 100)
        from scipy.stats import linregress
        slope, intercept, r, p, _ = linregress(x, y)
        rs, ps = spearmanr(x, y)
        ax.plot(xf, slope * xf + intercept, "--", color=BLUE, linewidth=1.5, alpha=0.7)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Gols sofridos por jogo", fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.2, linestyle="--")
        ax.text(0.04, 0.92,
                f"Pearson r={r:.3f} (p={p:.3f})\nSpearman ρ={rs:.3f} (p={ps:.3f})",
                transform=ax.transAxes, fontsize=8.5, color=BLUE,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#eaf4fc", edgecolor=BLUE, alpha=0.85))

    _scatter(axes[0], "dei_cont_med",
             "dei_cont mediano por chain",
             "dei_cont × Gols sofridos/jogo")
    _scatter(axes[1], "dei_supr_g2_med",
             "dei_supr_g2 mediano por chain",
             "dei_supr_g2 × Gols sofridos/jogo")

    patches = [
        mpatches.Patch(color=CORAL,  label="GA/jogo > 1.8 (defesa frágil)"),
        mpatches.Patch(color=GRAY,   label="GA/jogo médio"),
        mpatches.Patch(color=GREEN,  label="GA/jogo < 1.3 (defesa sólida)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    out = OUTDIR / "fig5_validacao.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Salvo: {out}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 6 — Scatter DEI de equipe × xG SOFRIDO/jogo (modelo de xG próprio)
# ════════════════════════════════════════════════════════════════════════════
def fig6_validacao_xg():
    xga_file = Path("data/processed/xga_team_v2.parquet")
    if not xga_file.exists():
        print("  Fig 6: xga_team_v2.parquet ausente — rode src/build_xg_v2.py. Pulando.")
        return
    xga = pd.read_parquet(xga_file)[["team", "xga_per_game"]]

    all_files = sorted(PER_SOA_DIR.glob("*.parquet"))
    per_soa = pd.concat(
        [pd.read_parquet(f, columns=["match_id", "def_team", "dei_cont", "dei_supr_g2"])
         for f in all_files], ignore_index=True)
    chain_sum = per_soa.groupby(["def_team", "match_id"])[["dei_cont", "dei_supr_g2"]].mean().reset_index()
    team_dei  = chain_sum.groupby("def_team")[["dei_cont", "dei_supr_g2"]].median().reset_index()
    team_dei.columns = ["team", "dei_cont_med", "dei_supr_g2_med"]

    merged = xga.merge(team_dei, on="team", how="inner")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Validação de desfecho — DEI de equipe × xG sofrido/jogo (PL 2024-25)\n"
                 "xG de modelo logístico próprio (distância + ângulo), ROC AUC 0.73",
                 fontsize=12, fontweight="bold")

    short = {
        "Liverpool": "LIV", "Arsenal": "ARS", "Manchester City": "MCI",
        "Chelsea": "CHE", "Newcastle United": "NEW", "Aston Villa": "AVL",
        "Nottingham Forest": "NFO", "Brighton & Hove Albion": "BHA",
        "AFC Bournemouth": "BOU", "Brentford": "BRE", "Fulham": "FUL",
        "Crystal Palace": "CRY", "Everton": "EVE", "West Ham": "WHU",
        "Manchester United": "MUN", "Wolverhampton Wanderers": "WOL",
        "Tottenham Hotspur": "TOT", "Leicester City": "LEI",
        "Ipswich Town": "IPS", "Southampton": "SOU",
    }

    def _scatter(ax, x_col, xlabel, title):
        from scipy.stats import linregress
        x = merged[x_col].values
        y = merged["xga_per_game"].values
        pt_colors = [CORAL if v > 1.8 else (GREEN if v < 1.3 else GRAY) for v in y]
        ax.scatter(x, y, c=pt_colors, s=70, zorder=3, alpha=0.9)
        for _, row in merged.iterrows():
            ax.annotate(short.get(row["team"], row["team"][:3].upper()),
                        (row[x_col], row["xga_per_game"]),
                        xytext=(4, 4), textcoords="offset points", fontsize=7.5)
        xf = np.linspace(x.min(), x.max(), 100)
        slope, intercept, r, p, _ = linregress(x, y)
        rs, ps = spearmanr(x, y)
        ax.plot(xf, slope * xf + intercept, "--", color=BLUE, linewidth=1.5, alpha=0.7)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("xG sofrido por jogo", fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.2, linestyle="--")
        ax.text(0.04, 0.92,
                f"Pearson r={r:.3f} (p={p:.3f})\nSpearman ρ={rs:.3f} (p={ps:.3f})",
                transform=ax.transAxes, fontsize=8.5, color=BLUE,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#eaf4fc", edgecolor=BLUE, alpha=0.85))

    _scatter(axes[0], "dei_cont_med",
             "dei_cont mediano por chain", "dei_cont × xG sofrido/jogo")
    _scatter(axes[1], "dei_supr_g2_med",
             "dei_supr_g2 mediano por chain", "dei_supr_g2 × xG sofrido/jogo")

    patches = [
        mpatches.Patch(color=CORAL,  label="xGA/jogo > 1.8 (defesa frágil)"),
        mpatches.Patch(color=GRAY,   label="xGA/jogo médio"),
        mpatches.Patch(color=GREEN,  label="xGA/jogo < 1.3 (defesa sólida)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    out = OUTDIR / "fig6_validacao_xg.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Salvo: {out}")


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Gerando figuras DEI v2 ...")
    fig1_posicional()
    fig2_top_jogadores()
    fig3_spearman()
    print("  Fig 4 (split-half): carregando arquivos per-SOA ...")
    fig4_split_half()
    print("  Fig 5 (validação) ...")
    fig5_validacao()
    print("  Fig 6 (validação xG) ...")
    fig6_validacao_xg()
    print(f"\nTodas as figuras salvas em {OUTDIR}/")
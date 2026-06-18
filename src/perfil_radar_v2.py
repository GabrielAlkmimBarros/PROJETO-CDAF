#!/usr/bin/env python3
"""perfil_radar_v2.py — Perfil defensivo via radar de percentis (DEI v2).

Transforma as métricas DEI em PERFIS de jogador: para cada defensor, um radar de
percentis (0–100) calculados DENTRO da família posicional. Mostra *que tipo* de
defensor o jogador é, não só "quão bom".

Eixos (curados, não-redundantes — ver docs/.../perfil-radar-defensivo-design.md):
  dei_cont      controle de fluxo de ameaça (líquido)
  dei_supr_g2   supressão contrafactual (xt²)
  dei_disc_v2   cobertura no momento do evento
(cont ⊥ disc_v2: ρ=-0.01; nenhum par > 0.85. Demais variantes são redundantes.)

Percentil por família posicional (grupos pequenos fundidos):
  CB | FB | Meio (DM+CM+AM) | Ataque (W+CF)   — população: linha, jogos > 13.

Saídas:
  results/dei_percentis.parquet (+ .csv)
  results/figures_v2/fig7_perfis_radar.png   (Huijsen + contrastes)

Uso:
  python src/perfil_radar_v2.py                # tabela + figura-exemplo + reliability
  python src/perfil_radar_v2.py --no-reliability
  # ou, no REPL:  from src.perfil_radar_v2 import plot_radar; plot_radar("Huijsen")
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# ── caminhos ────────────────────────────────────────────────────────────────
SEASON_FILE = Path("data/processed/dei_v2_season.parquet")
PER_SOA_DIR = Path("results/dei_per_soa")
OUTDIR      = Path("results/figures_v2")
PERC_OUT    = Path("results/dei_percentis.parquet")
PERC_CSV    = Path("results/dei_percentis.csv")
MIN_GAMES   = 13

# ── eixos do radar: (coluna _per_sec, rótulo) ────────────────────────────────
AXES = [
    ("dei_cont_per_sec",    "Controle de fluxo\n(dei_cont)"),
    ("dei_supr_g2_per_sec", "Supressão contraf.\n(dei_supr_g2)"),
    ("dei_disc_v2_per_sec", "Cobertura no evento\n(dei_disc_v2)"),
]
AXIS_METRICS = [a[0] for a in AXES]                                   # *_per_sec
RAW_METRICS  = [a[0].replace("_per_sec", "") for a in AXES]           # dei_cont, ...
PCT_COLS     = [m + "_pct" for m in RAW_METRICS]                      # dei_cont_pct, ...

# ── famílias posicionais (referência do percentil) ───────────────────────────
FAMILY = {
    "CB": "CB", "FB": "FB",
    "DM": "Meio", "CM": "Meio", "AM": "Meio",
    "W": "Ataque", "CF": "Ataque",
}
FAM_COLORS = {"CB": "#2980b9", "FB": "#27ae60", "Meio": "#d35400", "Ataque": "#e74c3c"}


# ════════════════════════════════════════════════════════════════════════════
# 1) Tabela de percentis
# ════════════════════════════════════════════════════════════════════════════
def build_percentiles():
    season = pd.read_parquet(SEASON_FILE)
    out = season[(season["pos_group"] != "GK") & (season["jogos"] > MIN_GAMES)].copy()
    out["familia"] = out["pos_group"].map(FAMILY)
    out = out[out["familia"].notna()].copy()

    # percentil 0–100 por ranking DENTRO da família (maior valor = maior percentil;
    # todos os eixos são "maior = melhor", inclusive dei_cont (menos negativo = melhor))
    for col, pct in zip(AXIS_METRICS, PCT_COLS):
        out[pct] = out.groupby("familia")[col].rank(pct=True) * 100

    keep = (["player_id", "name", "pos", "pos_group", "familia", "jogos", "n_soas"]
            + AXIS_METRICS + PCT_COLS)
    table = out[keep].sort_values(["familia", "name"]).reset_index(drop=True)

    PERC_OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(PERC_OUT, index=False)
    table.to_csv(PERC_CSV, index=False, encoding="utf-8")
    print(f"  Salvo {PERC_OUT} (+ .csv)  — {len(table)} jogadores")
    print("  Famílias:", table["familia"].value_counts().to_dict())
    return table


# ════════════════════════════════════════════════════════════════════════════
# 2) Radar
# ════════════════════════════════════════════════════════════════════════════
def _find(table, q):
    """Localiza jogador por player_id (numérico) ou trecho do nome (case-insensitive)."""
    if isinstance(q, (int, np.integer)) or (isinstance(q, str) and q.isdigit()):
        m = table[table["player_id"].astype(str) == str(q)]
    else:
        m = table[table["name"].str.contains(str(q), case=False, na=False)]
    if len(m) == 0:
        raise ValueError(f"Jogador não encontrado: {q!r}")
    return m.iloc[0]


def plot_radar(jogador, ax=None, table=None):
    """Desenha o radar de percentis de um jogador. Se ax=None, cria a figura."""
    if table is None:
        table = pd.read_parquet(PERC_OUT)
    row = _find(table, jogador)

    vals   = [float(row[p]) for p in PCT_COLS]
    labels = [a[1] for a in AXES]
    angles = np.linspace(0, 2 * np.pi, len(AXES), endpoint=False).tolist()
    vals_c, angles_c = vals + vals[:1], angles + angles[:1]

    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))

    color = FAM_COLORS.get(row["familia"], "#5d6d7e")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.plot(angles_c, vals_c, color=color, linewidth=2)
    ax.fill(angles_c, vals_c, color=color, alpha=0.25)

    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=6, color="#999")
    ax.set_rlabel_position(18)
    for ang, v in zip(angles, vals):
        ax.text(ang, min(v + 8, 104), f"{v:.0f}", ha="center", va="center",
                fontsize=9, fontweight="bold", color=color)

    ax.set_title(f"{row['name']}  ({row['pos']} · {row['familia']})\n"
                 f"{int(row['jogos'])} jogos · {int(row['n_soas'])} SOAs",
                 fontsize=9, fontweight="bold", pad=16)
    ax.grid(alpha=0.3)
    if own:
        plt.tight_layout()
        return fig, ax
    return ax


def _pick_exemplars(table):
    """Huijsen + 3 contrastes (um controle, um supressor lateral, um atacante)."""
    picks = []
    try:
        picks.append(_find(table, "Huijsen")["name"])
    except ValueError:
        picks.append(table[table["familia"] == "CB"].nlargest(1, "dei_disc_v2_pct")["name"].iloc[0])
    picks.append(table[table["familia"] == "Meio"].nlargest(1, "dei_cont_pct")["name"].iloc[0])
    picks.append(table[table["familia"] == "FB"].nlargest(1, "dei_supr_g2_pct")["name"].iloc[0])
    picks.append(table[table["familia"] == "Ataque"].nlargest(1, "dei_disc_v2_pct")["name"].iloc[0])
    # remove duplicatas preservando ordem
    seen, uniq = set(), []
    for p in picks:
        if p not in seen:
            seen.add(p); uniq.append(p)
    return uniq


def fig_perfis(table, rel=None):
    nomes = _pick_exemplars(table)
    n = len(nomes)
    ncol = 2
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 5.2 * nrow),
                             subplot_kw=dict(polar=True))
    axes = np.array(axes).reshape(-1)
    for ax, nome in zip(axes, nomes):
        plot_radar(nome, ax=ax, table=table)
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Perfis defensivos — radar de percentis por família posicional (PL 2024-25)",
                 fontsize=13, fontweight="bold", y=0.99)
    footer = ("Percentil 0–100 dentro da família (CB | FB | Meio | Ataque), jogadores de linha com >13 jogos. "
              "Maior = melhor em todos os eixos.")
    if rel:
        footer += "\nConfiabilidade split-half (ρ): " + " · ".join(
            f"{m.replace('dei_','')}={mu:.2f}" for m, (mu, _sd) in rel.items())
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8, color="#555")

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    out = OUTDIR / "fig7_perfis_radar.png"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Salvo {out}  (perfis: {', '.join(nomes)})")


# ════════════════════════════════════════════════════════════════════════════
# 3) Confiabilidade split-half dos 3 eixos (mesma lógica da fig4)
# ════════════════════════════════════════════════════════════════════════════
def check_reliability(n_splits=60, min_chains=10, seed=42):
    files = sorted(PER_SOA_DIR.glob("*.parquet"))
    per = pd.concat(
        [pd.read_parquet(f, columns=["player_id", "chain_id"] + RAW_METRICS) for f in files],
        ignore_index=True)
    rng = np.random.default_rng(seed)
    pc  = per.groupby("player_id")["chain_id"].nunique()
    sub = per[per["player_id"].isin(pc[pc >= min_chains].index)]

    res = {m: [] for m in RAW_METRICS}
    for _ in range(n_splits):
        A, B = [], []
        for _pid, grp in sub.groupby("player_id"):
            ch = grp["chain_id"].unique().copy()
            rng.shuffle(ch)
            mask = grp["chain_id"].isin(ch[:len(ch) // 2])
            A.append(grp[mask][["player_id"] + RAW_METRICS])
            B.append(grp[~mask][["player_id"] + RAW_METRICS])
        aA = pd.concat(A).groupby("player_id")[RAW_METRICS].sum()
        aB = pd.concat(B).groupby("player_id")[RAW_METRICS].sum()
        common = aA.index.intersection(aB.index)
        for m in RAW_METRICS:
            x, y = aA.loc[common, m], aB.loc[common, m]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 3:
                res[m].append(float(spearmanr(x[ok], y[ok]).statistic))
    rel = {m: (float(np.mean(v)), float(np.std(v))) for m, v in res.items()}
    print(f"  Split-half ({n_splits} splits, min {min_chains} chains):")
    for m, (mu, sd) in rel.items():
        flag = "OK" if mu >= 0.70 else "<0.70"
        print(f"    {m:14s} ρ={mu:.3f} ± {sd:.3f}  [{flag}]")
    return rel


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reliability", action="store_true", help="pula o split-half")
    args = ap.parse_args()

    print("Perfil defensivo (radar de percentis) ...")
    table = build_percentiles()
    rel = None if args.no_reliability else check_reliability()
    fig_perfis(table, rel=rel)
    print("Concluído.")


if __name__ == "__main__":
    main()

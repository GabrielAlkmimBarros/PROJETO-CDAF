#!/usr/bin/env python3
"""perfil_radar_v2.py — Perfil defensivo via radar (DEI v2).

Transforma as métricas DEI em PERFIS de jogador. Dois modos de normalização,
porque respondem perguntas diferentes:

  • "pct"  (padrão): percentil 0–100 DENTRO da família posicional.
           → "Que *tipo* de defensor ele é, para a posição dele?" (estilo)
           Compare apenas jogadores da MESMA família (zagueiro com zagueiro).
  • "abs": min-max robusto (p01–p99) GLOBAL por eixo, sobre todos os de linha.
           → "*Quanto* ele contribui em absoluto, vs a liga?" (magnitude)
           Mostra que um zagueiro defende muito mais que um ponta, mas achata
           as diferenças DENTRO de cada posição.

Eixos (curados, não-redundantes — ver docs/.../perfil-radar-defensivo-design.md):
  dei_cont      controle de fluxo de ameaça (líquido)
  dei_supr_g2   supressão contrafactual (xt²)
  dei_disc_v2   cobertura no momento do evento

Famílias (referência do percentil): CB | FB | Meio (DM+CM+AM) | Ataque (W+CF).
População: jogadores de linha com jogos > 13.

Saídas:
  results/dei_percentis.parquet (+ .csv)   — percentis e valores absolutos escalados
  results/figures_v2/fig7_perfis_cb.png    — 4 zagueiros contrastantes (modo pct)
  results/figures_v2/fig8_perfis_absoluto.png — cross-posição (modo abs)

Uso:
  python src/perfil_radar_v2.py
  python src/perfil_radar_v2.py --no-reliability
  # REPL: from src.perfil_radar_v2 import plot_radar
  #       plot_radar("Saliba")                # percentil entre CBs
  #       plot_radar("Saliba", mode="abs")    # magnitude vs liga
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
PCT_COLS     = [m + "_pct" for m in RAW_METRICS]                      # *_pct (família)
ABS_COLS     = [m + "_abs" for m in RAW_METRICS]                      # *_abs (global)

# ── famílias posicionais (referência do percentil) ───────────────────────────
FAMILY = {
    "CB": "CB", "FB": "FB",
    "DM": "Meio", "CM": "Meio", "AM": "Meio",
    "W": "Ataque", "CF": "Ataque",
}
FAM_COLORS = {"CB": "#2980b9", "FB": "#27ae60", "Meio": "#d35400", "Ataque": "#e74c3c"}


# ════════════════════════════════════════════════════════════════════════════
# 1) Tabela de percentis (+ absolutos escalados)
# ════════════════════════════════════════════════════════════════════════════
def build_percentiles():
    season = pd.read_parquet(SEASON_FILE)
    out = season[(season["pos_group"] != "GK") & (season["jogos"] > MIN_GAMES)].copy()
    out["familia"] = out["pos_group"].map(FAMILY)
    out = out[out["familia"].notna()].copy()

    # (a) percentil 0–100 DENTRO da família (maior valor = maior percentil;
    #     todos os eixos são "maior = melhor", inclusive dei_cont)
    for col, pct in zip(AXIS_METRICS, PCT_COLS):
        out[pct] = out.groupby("familia")[col].rank(pct=True) * 100

    # (b) absoluto: min-max robusto (p01–p99) GLOBAL por eixo, sobre todos de linha
    for col, ab in zip(AXIS_METRICS, ABS_COLS):
        lo, hi = out[col].quantile(0.01), out[col].quantile(0.99)
        span = (hi - lo) or 1.0
        out[ab] = ((out[col] - lo) / span).clip(0, 1) * 100

    keep = (["player_id", "name", "pos", "pos_group", "familia", "jogos", "n_soas"]
            + AXIS_METRICS + PCT_COLS + ABS_COLS)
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


def plot_radar(jogador, ax=None, table=None, mode="pct"):
    """Radar de um jogador. mode='pct' (percentil na família) ou 'abs' (magnitude global)."""
    if table is None:
        table = pd.read_parquet(PERC_OUT)
    row  = _find(table, jogador)
    cols = PCT_COLS if mode == "pct" else ABS_COLS

    vals   = [float(row[c]) for c in cols]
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
    ax.tick_params(axis="x", pad=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=6, color="#999")
    ax.set_rlabel_position(18)
    for ang, v in zip(angles, vals):
        ax.text(ang, min(v + 9, 105), f"{v:.0f}", ha="center", va="center",
                fontsize=9, fontweight="bold", color=color)

    ax.set_title(f"{row['name']}  ({row['pos']} · {row['familia']})\n"
                 f"{int(row['jogos'])} jogos · {int(row['n_soas'])} SOAs",
                 fontsize=9, fontweight="bold", pad=24)
    ax.grid(alpha=0.3)
    if own:
        plt.tight_layout()
        return fig, ax
    return ax


def _pick_family_contrasts(table, familia, n=4):
    """N jogadores da mesma família com perfis distintos (extremo de cada eixo + 1 equilibrado)."""
    fam = table[table["familia"] == familia]
    picks = [fam.nlargest(1, c)["name"].iloc[0] for c in PCT_COLS]   # top de cada eixo
    bal = fam.assign(_min=fam[PCT_COLS].min(axis=1))
    picks.append(bal.nlargest(1, "_min")["name"].iloc[0])           # mais equilibrado
    seen, uniq = set(), []
    for p in picks:
        if p not in seen:
            seen.add(p); uniq.append(p)
    return uniq[:n]


def _fig_grid(table, nomes, mode, fname, title, sub, rel=None):
    n, ncol = len(nomes), 2
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 5.6 * nrow),
                             subplot_kw=dict(polar=True))
    axes = np.array(axes).reshape(-1)
    for ax, nome in zip(axes, nomes):
        plot_radar(nome, ax=ax, table=table, mode=mode)
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    footer = sub
    if rel:
        footer += "\nConfiabilidade split-half (ρ): " + " · ".join(
            f"{m.replace('dei_','')}={mu:.2f}" for m, (mu, _sd) in rel.items())
    fig.text(0.5, 0.005, footer, ha="center", fontsize=8, color="#555")

    plt.subplots_adjust(hspace=0.5, wspace=0.35, top=0.91, bottom=0.08)
    out = OUTDIR / fname
    OUTDIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Salvo {out}  ({', '.join(nomes)})")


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
        print(f"    {m:14s} ρ={mu:.3f} ± {sd:.3f}  [{'OK' if mu >= 0.70 else '<0.70'}]")
    return rel


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reliability", action="store_true", help="pula o split-half")
    args = ap.parse_args()

    print("Perfil defensivo (radar) ...")
    table = build_percentiles()
    rel = None if args.no_reliability else check_reliability()

    # (1) modo PERCENTIL — contrastes DENTRO da mesma família (zagueiros)
    cbs = _pick_family_contrasts(table, "CB")
    _fig_grid(table, cbs, "pct", "fig7_perfis_cb.png",
              "Perfis defensivos — zagueiros (percentil ENTRE zagueiros, PL 2024-25)",
              "Percentil 0–100 dentro da família CB. Maior = melhor. Compara só zagueiro com zagueiro.",
              rel=rel)

    # (2) modo ABSOLUTO — cross-posição, mostra magnitude vs liga
    cross = []
    for q, fam in [("Huijsen", "CB"), ("Kalvin Phillips", "Meio"),
                   ("Lewis Hall", "FB"), ("Ben Johnson", "Ataque")]:
        try:
            cross.append(_find(table, q)["name"])
        except ValueError:
            cross.append(table[table["familia"] == fam].nlargest(1, "dei_supr_g2_abs")["name"].iloc[0])
    _fig_grid(table, cross, "abs", "fig8_perfis_absoluto.png",
              "Magnitude defensiva ABSOLUTA — escala min-max da liga (PL 2024-25)",
              "Eixo = posição do valor bruto _per_sec na liga (p01–p99). Mostra que zagueiro defende mais que ponta.",
              rel=rel)
    print("Concluído.")


if __name__ == "__main__":
    main()

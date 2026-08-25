#!/usr/bin/env python3
"""Análise pós-correções: antes/depois + verificação dos pareceres do revisor."""
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

pd.set_option("display.width", 200)
ROOT = "/scratch/gabriel.alkmim/PROJETO-CDAF"
SEASON = f"{ROOT}/data/processed/dei_v2_season.parquet"
XGA = f"{ROOT}/data/processed/xga_team_v2.parquet"

AXES = {"Contenção": "dei_cont", "Ocupação": "dei_occ", "Cobertura": "dei_disc_v2"}


def sec(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ── carrega ────────────────────────────────────────────────────────────────
season = pd.read_parquet(SEASON)
line = season[~season["is_gk"]].copy()
files = sorted(glob.glob(f"{ROOT}/results/dei_per_soa/*.parquet"))
ps = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
xga = pd.read_parquet(XGA)
xga["gols_sof_jogo"] = xga["goals_conceded"] / xga["jogos"]

print(f"season: {len(season)} jog ({len(line)} linha) | per_soa: {len(ps):,} linhas, "
      f"{ps['chain_id'].nunique()} SOAs, {ps['match_id'].nunique()} jogos")


def rho(a, b, d):
    m = np.isfinite(d[a]) & np.isfinite(d[b])
    return spearmanr(d[a][m], d[b][m]).statistic


# ═══════════════════════════════════════════════════════════════════════════
# PARTE 1 — NÚMEROS DO ARTIGO: ANTES vs DEPOIS
# ═══════════════════════════════════════════════════════════════════════════

# ── 1A. Validação por desfecho de equipe (Tabela 3) ────────────────────────
sec("1A. TABELA 3 — correlação eixos×desfecho de equipe (n=20 times)")
# time de cada jogador = club; média do eixo por time; correlaciona com gols/xga
name2xga = xga.set_index("team")
teams = []
for club, g in line.groupby("club"):
    if club in name2xga.index:
        row = {"club": club}
        for ax, col in AXES.items():
            row[ax] = g[f"{col}_per_sec"].mean()
        row["gols_sof_jogo"] = name2xga.loc[club, "gols_sof_jogo"]
        row["xga_jogo"] = name2xga.loc[club, "xga_per_game"]
        teams.append(row)
td = pd.DataFrame(teams)
print(f"times casados: {len(td)}/20")
print(f"\n{'Eixo':<12} {'r(gols)':>9} {'p':>7} {'r(xGA)':>9} {'p':>7}")
old_t3 = {"Contenção": (0.34, 0.14, 0.24, 0.31),
          "Ocupação": (0.34, 0.14, 0.57, 0.008),
          "Cobertura": (0.49, 0.03, 0.58, 0.008)}
for ax in AXES:
    rg, pg = pearsonr(td[ax], td["gols_sof_jogo"])
    rx, px = pearsonr(td[ax], td["xga_jogo"])
    o = old_t3[ax]
    print(f"{ax:<12} {rg:>+9.2f} {pg:>7.3f} {rx:>+9.2f} {px:>7.3f}   "
          f"| ANTES: r_gols={o[0]:+.2f}(p{o[1]:.2f}) r_xGA={o[2]:+.2f}(p{o[3]:.3f})")

# ── 1B. Confiabilidade split-half por SOA (§4.1) ───────────────────────────
sec("1B. §4.1 — confiabilidade split-half POR SOA (100 iter)")
elig = ps.groupby("player_id").filter(lambda g: g["chain_id"].nunique() >= 10)
pids = elig["player_id"].unique()
old_sh = {"Contenção": 0.963, "Ocupação": 0.990, "Cobertura": 0.964}
rng = np.random.default_rng(42)
for ax, col in AXES.items():
    rr = []
    for _ in range(100):
        A, B = {}, {}
        for pid, g in elig.groupby("player_id"):
            ch = g["chain_id"].unique()
            rng.shuffle(ch)
            h = len(ch) // 2
            s1 = g[g["chain_id"].isin(ch[:h])]
            s2 = g[g["chain_id"].isin(ch[h:])]
            sec1, sec2 = s1["seconds"].sum(), s2["seconds"].sum()
            if sec1 > 0 and sec2 > 0:
                A[pid] = s1[col].sum() / sec1
                B[pid] = s2[col].sum() / sec2
        k = list(A)
        rr.append(spearmanr([A[i] for i in k], [B[i] for i in k]).statistic)
    print(f"  {ax:<12} ρ = {np.mean(rr):.3f} ± {np.std(rr):.3f}   | ANTES: {old_sh[ax]:.3f}")

# ── 1C. Tabela 2 — top-10 por eixo (valor bruto per_sec) ───────────────────
sec("1C. TABELA 2 — top-10 por eixo (per_sec, jogadores de linha)")
for ax, col in AXES.items():
    c = f"{col}_per_sec"
    asc = (ax == "Contenção")  # contenção: menos negativo = melhor ⇒ top = maiores (asc=False também)
    top = line.sort_values(c, ascending=False).head(10)
    print(f"\n  {ax} ({col}_per_sec) — top 10:")
    for _, r in top.iterrows():
        print(f"    {r['name'][:22]:<22} {r['pos']:<4} {r[c]:+.4g}")

# ── 1D. Fig 3 — Huijsen vs Senesi (percentis intra-família CB) ─────────────
sec("1D. FIG 3 — Huijsen vs Senesi (percentis intra-família)")
fam = line[line["pos_group"] == "CB"]
def pct(name, col):
    sub = line[line["name"].str.contains(name, case=False, na=False)]
    if sub.empty: return None
    v = sub.iloc[0][f"{col}_per_sec"]
    return round(100 * (fam[f"{col}_per_sec"] < v).mean())
old_fig3 = {"Huijsen": {"Contenção": 14, "Ocupação": 95, "Cobertura": 100},
            "Senesi": {"Contenção": 68, "Ocupação": 98, "Cobertura": 3}}
for nm in ["Huijsen", "Senesi"]:
    print(f"\n  {nm}:")
    for ax, col in AXES.items():
        p = pct(nm, col)
        print(f"    {ax:<12} percentil AGORA={p}   | ANTES={old_fig3[nm][ax]}")

print("\n[parte 1 concluída]")

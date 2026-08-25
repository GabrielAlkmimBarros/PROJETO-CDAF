#!/usr/bin/env python3
"""Parte 2 — verificação dos pareceres do revisor com os dados novos."""
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = "/scratch/gabriel.alkmim/PROJETO-CDAF"
season = pd.read_parquet(f"{ROOT}/data/processed/dei_v2_season.parquet")
line = season[~season["is_gk"]].copy()
files = sorted(glob.glob(f"{ROOT}/results/dei_per_soa/*.parquet"))
ps = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def sec(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)
def rho(a, b, d=line):
    m = np.isfinite(d[a]) & np.isfinite(d[b]); return spearmanr(d[a][m], d[b][m]).statistic


# ── P1 — matriz de correlação: dei_occ é ocupação honesta? ─────────────────
sec("PARECER 1 & 7 — matriz de correlação entre variantes (ρ Spearman, linha)")
pairs = [("dei_occ_per_sec", "dei_pc_only_per_sec", "occ(NOVO v²·d) × pc_only"),
         ("dei_supr_g2_per_sec", "dei_pc_only_per_sec", "supr_g2(ANTIGO contrafactual) × pc_only"),
         ("dei_occ_per_sec", "dei_full_per_sec", "occ(v²) × full(v¹)"),
         ("dei_occ_per_sec", "dei_occ_cube_per_sec", "occ(v²) × occ_cube(v³)"),
         ("dei_occ_per_sec", "dei_supr_g2_per_sec", "occ(NOVO) × supr_g2(ANTIGO)"),
         ("dei_cont_per_sec", "dei_cont_dyn_per_sec", "cont(ω estático) × cont_dyn(ω dinâmico)"),
         ("dei_cont_per_sec", "dei_occ_per_sec", "cont × occ (eixos devem ser ~indep)"),
         ("dei_cont_per_sec", "dei_disc_v2_per_sec", "cont × disc"),
         ("dei_occ_per_sec", "dei_disc_v2_per_sec", "occ × disc")]
for a, b, lab in pairs:
    print(f"  ρ = {rho(a, b):+.3f}   {lab}")

# ── P2 — sensibilidade do expoente v^α (occ) ───────────────────────────────
sec("PARECER v^α — estabilidade do ranking de OCUPAÇÃO por expoente")
print(f"  ρ(v¹, v²) = {rho('dei_full_per_sec','dei_occ_per_sec'):+.3f}")
print(f"  ρ(v², v³) = {rho('dei_occ_per_sec','dei_occ_cube_per_sec'):+.3f}")
print(f"  ρ(v¹, v³) = {rho('dei_full_per_sec','dei_occ_cube_per_sec'):+.3f}")

# ── P5a — split-half POR JOGO (par vs ímpar), não por SOA ──────────────────
sec("PARECER 5a — split-half POR JOGO (par/ímpar) vs por SOA")
AXES = {"Contenção": "dei_cont", "Ocupação": "dei_occ", "Cobertura": "dei_disc_v2"}
elig = ps.groupby("player_id").filter(lambda g: g["match_id"].nunique() >= 6)
for ax, col in AXES.items():
    A, B = {}, {}
    for pid, g in elig.groupby("player_id"):
        mids = sorted(g["match_id"].unique())
        odd = g[g["match_id"].isin(mids[::2])]
        even = g[g["match_id"].isin(mids[1::2])]
        s1, s2 = odd["seconds"].sum(), even["seconds"].sum()
        if s1 > 0 and s2 > 0:
            A[pid] = odd[col].sum() / s1; B[pid] = even[col].sum() / s2
    k = list(A)
    r = spearmanr([A[i] for i in k], [B[i] for i in k]).statistic
    print(f"  {ax:<12} ρ_por_jogo = {r:.3f}   (n={len(k)})")

# ── P5b — variância explicada por TIME + POSIÇÃO (confundimento) ───────────
sec("PARECER 5b — variância dos eixos explicada por TIME+POSIÇÃO (R²)")
import statsmodels.formula.api as smf
for ax, col in AXES.items():
    d = line[[f"{col}_per_sec", "club", "pos_group"]].dropna().rename(columns={f"{col}_per_sec": "y"})
    m = smf.ols("y ~ C(club) + C(pos_group)", data=d).fit()
    mp = smf.ols("y ~ C(pos_group)", data=d).fit()
    mc = smf.ols("y ~ C(club)", data=d).fit()
    print(f"  {ax:<12} R²(time+pos)={m.rsquared:.3f}  | só_pos={mp.rsquared:.3f}  só_time={mc.rsquared:.3f}")

# ── P_tau — estabilidade do ranking por τ ──────────────────────────────────
sec("PARECER τ — estabilidade do ranking por limiar τ (Spearman entre rankings)")
def rank_at_tau(tau, col):
    sub = ps[ps["delta_xt_sum"] > tau]
    g = sub.groupby("player_id").agg(v=(col, "sum"), s=("seconds", "sum"),
                                     nch=("chain_id", "nunique"))
    g = g[g["nch"] >= 10]
    return (g["v"] / g["s"]).rename(col)
for ax, col in AXES.items():
    r005 = rank_at_tau(0.005, col); r015 = rank_at_tau(0.015, col); r030 = rank_at_tau(0.030, col)
    j1 = r005.index.intersection(r015.index); j2 = r015.index.intersection(r030.index)
    p1 = spearmanr(r005[j1], r015[j1]).statistic
    p2 = spearmanr(r015[j2], r030[j2]).statistic
    print(f"  {ax:<12} ρ(τ.005,τ.015)={p1:.3f}  ρ(τ.015,τ.030)={p2:.3f}")

# ── P4 — assimetria LB/RB (deve ter melhorado com occ honesto) ─────────────
sec("PARECER 4 — assimetria esquerda/direita (dei_occ NOVO)")
for col in ["dei_occ_per_sec", "dei_cont_per_sec"]:
    print(f"\n  {col}:")
    for p in ["LB", "RB", "LCB", "RCB"]:
        s = line[line["pos"] == p][col].dropna()
        if len(s): print(f"    {p:4s} n={len(s):3d} média={s.mean():+.4g} mediana={s.median():+.4g}")

# ── P_bonf — Bonferroni na Tabela 3 ────────────────────────────────────────
sec("PARECER Bonferroni — 6 testes na Tabela 3")
import pandas as pd2
xga = pd.read_parquet(f"{ROOT}/data/processed/xga_team_v2.parquet")
xga["gols_sof_jogo"] = xga["goals_conceded"] / xga["jogos"]
n2 = xga.set_index("team")
rows = []
for club, g in line.groupby("club"):
    if club in n2.index:
        rows.append({"club": club, **{ax: g[f"{c}_per_sec"].mean() for ax, c in AXES.items()},
                     "gols": n2.loc[club, "gols_sof_jogo"], "xga": n2.loc[club, "xga_per_game"]})
td = pd.DataFrame(rows)
ps_list = []
for ax in AXES:
    for out in ["gols", "xga"]:
        _, p = pearsonr(td[ax], td[out]); ps_list.append((f"{ax}×{out}", p))
print("  p bruto vs Bonferroni (×6), α=0.05:")
for name, p in ps_list:
    print(f"    {name:<20} p={p:.3f}  Bonf={min(p*6,1):.3f}  {'SIG' if p*6<0.05 else 'n.s.'}")
print("\n[parte 2 concluída]")

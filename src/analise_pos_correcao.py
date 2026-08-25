#!/usr/bin/env python3
"""Analise pos-correcao: novos vs antigos + verificacao dos pareceres."""
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

pd.set_option("display.width", 170)
season = pd.read_parquet("data/processed/dei_v2_season.parquet")
line = season[~season["is_gk"]].copy()
xga = pd.read_parquet("data/processed/xga_team_v2.parquet")
xga["gols_sof_jogo"] = xga["goals_conceded"] / xga["jogos"]
AX = {"Contencao": "dei_cont", "Ocupacao": "dei_occ", "Cobertura": "dei_disc_v2"}

def sec(t): print("\n" + "="*78 + f"\n{t}\n" + "="*78)

sec("1A -- TABELA 3: correlacao dos 3 eixos (media/equipe) com desfecho")
tm = line.groupby("club").agg(**{f"{m}_per_sec": (f"{m}_per_sec","mean") for m in AX.values()})
tm = tm.reset_index().merge(xga[["team","xga_per_game","gols_sof_jogo"]], left_on="club", right_on="team", how="inner")
print(f"equipes casadas: {len(tm)}\n")
print(f"{'Eixo':<12} | r(gols)  p     | r(xGA)   p")
for nm,m in AX.items():
    c=f"{m}_per_sec"; rg,pg=pearsonr(tm[c],tm["gols_sof_jogo"]); rx,px=pearsonr(tm[c],tm["xga_per_game"])
    print(f"{nm:<12} | {rg:+.2f}   {pg:.3f} | {rx:+.2f}   {px:.3f}")
print("[ANTIGO] Cont: gols+0.34(.14) xG+0.24(.31) | Ocup(supr): gols+0.34(.14) xG+0.57(<.01) | Cob: gols+0.49(.03) xG+0.58(<.01)")

sec("1B -- SPLIT-HALF por SOA (repro 4.1) e por JOGO par/impar")
per = pd.concat([pd.read_parquet(f) for f in glob.glob("results/dei_per_soa/*.parquet")], ignore_index=True)
print(f"per-SOA: {len(per):,} linhas, {per['player_id'].nunique()} jogadores")
def split_half(per, metric, by="chain", n_iter=100, min_n=10, seed=42):
    rng=np.random.default_rng(seed); cnt=per.groupby("player_id").size()
    sub=per[per["player_id"].isin(cnt[cnt>=min_n].index)]
    if by=="chain":
        rhos=[]
        for _ in range(n_iter):
            a,b={},{}
            for pid,g in sub.groupby("player_id"):
                idx=g.index.values.copy(); rng.shuffle(idx); h=len(idx)//2
                a[pid]=g.loc[idx[:h],metric].sum(); b[pid]=g.loc[idx[h:],metric].sum()
            s=pd.DataFrame({"a":a,"b":b}); rhos.append(spearmanr(s["a"],s["b"]).statistic)
        return float(np.mean(rhos)), sub["player_id"].nunique()
    sub=sub.copy(); sub["par"]=sub["match_id"]%2
    agg=sub.groupby(["player_id","par"])[metric].sum().unstack().dropna()
    return spearmanr(agg[0],agg[1]).statistic, len(agg)
OLD={"Contencao":0.963,"Ocupacao":0.990,"Cobertura":0.964}
print(f"\n{'Eixo':<12} | por SOA (novo) | antigo | por JOGO (novo)")
for nm,m in AX.items():
    r1,n1=split_half(per,m,"chain"); r2,n2=split_half(per,m,"game")
    print(f"{nm:<12} | rho={r1:.3f} (n={n1}) | {OLD[nm]:.3f} | rho={r2:.3f} (n={n2})")

sec("2 (parecer 1+7) -- MATRIZ DE CORRELACAO entre variantes")
variants=["dei_cont","dei_cont_dyn","dei_occ","dei_occ_cube","dei_full","dei_supr_g2","dei_pc_only","dei_xt_only","dei_zone","dei_disc_v2"]
M=line[[f"{v}_per_sec" for v in variants]].corr(method="spearman")
M.columns=[c.replace("_per_sec","") for c in M.columns]; M.index=M.columns
print(M.round(2).to_string())
print("\n>>> p1: dei_occ (NOVO) vs pc_only: rho=%.3f" % M.loc["dei_occ","dei_pc_only"])
print(">>> p1: dei_supr_g2 (ANTIGO) vs pc_only: rho=%.3f" % M.loc["dei_supr_g2","dei_pc_only"])
print(">>> p2: dei_cont (estatico) vs dei_cont_dyn: rho=%.3f" % M.loc["dei_cont","dei_cont_dyn"])

sec("3 (parecer 5) -- VARIANCIA EXPLICADA por time+posicao (R2)")
import statsmodels.formula.api as smf
for nm,m in AX.items():
    d=line[[f"{m}_per_sec","club","pos_group"]].dropna().rename(columns={f"{m}_per_sec":"y"})
    print(f"  {nm:<12} R2 = {smf.ols('y ~ C(club) + C(pos_group)', data=d).fit().rsquared:.3f}")
print("  (R2>0.7 => estilo coletivo/posicao domina)")

sec("4 (parecer 3) -- dei_disc SEM hack vs desfecho")
c="dei_disc_v2_per_sec"; rg,pg=pearsonr(tm[c],tm["gols_sof_jogo"]); rx,px=pearsonr(tm[c],tm["xga_per_game"])
print(f"  dei_disc CRU vs gols: r={rg:+.2f} (p={pg:.3f}) | vs xGA: r={rx:+.2f} (p={px:.3f})")
print(f"  [ANTIGO COM hack] gols +0.49 (p=.03), xGA +0.58 (p<.01)")

sec("5 (parecer tau) -- estabilidade do ranking vs tau")
def rank_tau(per,tau,m):
    s=per[per["delta_xt_sum"]>tau]; a=s.groupby("player_id").agg(v=(m,"sum"),sec=("seconds","sum"))
    a=a[a["sec"]>=600]; return a["v"]/a["sec"]
base=rank_tau(per,0.015,"dei_cont")
for tau in [0.005,0.010,0.030]:
    o=rank_tau(per,tau,"dei_cont"); cm=base.index.intersection(o.index)
    print(f"  rho(dei_cont) tau=0.015 vs {tau:<5}: {spearmanr(base[cm],o[cm]).statistic:.3f} (n={len(cm)})")

sec("6 (parecer v^a) -- expoente do valor de zona")
for a,m in [("v1 dei_full","dei_full"),("v2 dei_occ","dei_occ"),("v3 dei_occ_cube","dei_occ_cube")]:
    print(f"  {a:<16} rho c/ pc_only = {spearmanr(line[f'{m}_per_sec'],line['dei_pc_only_per_sec']).statistic:+.3f}")

sec("7 (parecer 4) -- assimetria LB vs RB")
for nm,m in AX.items():
    row="  %s:"%nm
    for p in ["LB","RB","LCB","RCB"]:
        s=line[line["pos"]==p][f"{m}_per_sec"].dropna()
        if len(s): row+=f"  {p}={s.mean():+.3g}(n{len(s)})"
    print(row)

sec("8 -- TABELA 2: top-10 por eixo (novo)")
for nm,m in AX.items():
    print(f"\n{nm} ({m}_per_sec):")
    for _,r in line.sort_values(f"{m}_per_sec",ascending=False).head(10).iterrows():
        print(f"   {str(r['name'])[:22]:<22} {str(r['pos']):<4} {r[f'{m}_per_sec']:+.4g}")
print("\nOK.")

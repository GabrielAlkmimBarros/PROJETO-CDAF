#!/usr/bin/env python3
"""Análise final canônica: τ=0.015 + >19 jogos. Re-agrega dos per-SOA (não re-roda
o pipeline), salva season filtrada e imprime todos os números do artigo."""
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = "/scratch/gabriel.alkmim/PROJETO-CDAF"
TAU = 0.015
MINGAMES = 19
POS_GROUP = {"RCB":"CB","LCB":"CB","MCB":"CB","CB":"CB","RB":"FB","LB":"FB","RWB":"FB",
             "LWB":"FB","LW":"W","RW":"W","LM":"W","RM":"W","DM":"DM","CM":"CM","AM":"AM",
             "CF":"CF","GK":"GK"}
FAM = {"CB":"CB","FB":"FB","DM":"Meio","CM":"Meio","AM":"Meio","W":"W","CF":"CF"}
METRICS = ["dei_cont","dei_cont_dyn","dei_credit","dei_debit","dei_zone","dei_supr",
           "dei_supr_g2","dei_occ","dei_occ_cube","dei_full","dei_full_top","dei_pc_only",
           "dei_xt_only","dei_disc_v2"]
AXES = {"Contenção":"dei_cont","Ocupação":"dei_occ","Cobertura":"dei_disc_v2"}


def sec(t): print("\n"+"="*78+f"\n{t}\n"+"="*78)


# ── carrega per-SOA e filtra τ ─────────────────────────────────────────────
ps = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{ROOT}/results/dei_per_soa/*.parquet")],
               ignore_index=True)
ps = ps[ps["delta_xt_sum"] > TAU].copy()
print(f"per-SOA em τ>{TAU}: {len(ps):,} linhas, {ps['chain_id'].nunique()} SOAs, {ps['match_id'].nunique()} jogos")

# ── re-agrega por jogador (mesma lógica do do_merge) ───────────────────────
g = ps.groupby("player_id")
season = g[METRICS + ["seconds"]].sum()
season["n_soas"] = g["chain_id"].nunique()
season["jogos"] = g["match_id"].nunique()
season["name"] = g["name"].first()
season["club"] = g["def_team"].agg(lambda s: s.value_counts().index[0])
pos_mode = ps.groupby("player_id")["pos"].agg(lambda s: s.value_counts().index[0])
season["pos"] = pos_mode
season["pos_group"] = season["pos"].map(POS_GROUP).fillna("OTHER")
season["is_gk"] = season["pos"] == "GK"
season["fam"] = season["pos_group"].map(FAM)
# terço defensivo (média ponderada por segundos)
ft = ps[["player_id","frac_terco_def","seconds"]].dropna()
ft["w"] = ft["frac_terco_def"]*ft["seconds"]
ftg = ft.groupby("player_id")[["w","seconds"]].sum()
season["frac_terco_def"] = (ftg["w"]/ftg["seconds"]).reindex(season.index)
sec_ = season["seconds"].replace(0,np.nan)
for m in METRICS:
    season[m+"_per_sec"] = season[m]/sec_
season = season.reset_index()
season.to_parquet(f"{ROOT}/data/processed/dei_v2_season_tau015.parquet", index=False)
print(f"season salva: {len(season)} jogadores (>=600s implícito nos per-SOA? não — todos)")

# população de análise: linha com >MINGAMES jogos
line = season[(~season["is_gk"]) & (season["jogos"] > MINGAMES)].copy()
print(f"População de análise (linha, >{MINGAMES} jogos): {len(line)}  | famílias: {line['fam'].value_counts().to_dict()}")

def rho(a,b,d=line):
    m=np.isfinite(d[a])&np.isfinite(d[b]); return spearmanr(d[a][m],d[b][m]).statistic

# ── TABELA 2 — top-10 por eixo (bruto per_sec) ─────────────────────────────
sec("TABELA 2 — top-10 por eixo (per_sec bruto, >19 jogos)")
for ax,col in AXES.items():
    c=col+"_per_sec"
    print(f"\n  {ax}:")
    for i,(_,r) in enumerate(line.sort_values(c,ascending=False).head(10).iterrows(),1):
        print(f"   {i:2d}. {r['name'][:22]:<22} {r['pos']:<4} {r[c]:+.4g}")

# ── SPLIT-HALF por SOA e por jogo ──────────────────────────────────────────
sec("§4.1 — split-half por SOA e por jogo")
def split_half(mode):
    elig = ps.groupby("player_id").filter(
        lambda gg: (gg["chain_id"].nunique()>=10) if mode=="soa" else (gg["match_id"].nunique()>=6))
    out={}
    rng=np.random.default_rng(42)
    for ax,col in AXES.items():
        if mode=="soa":
            rr=[]
            for _ in range(100):
                A,B={},{}
                for pid,gg in elig.groupby("player_id"):
                    ch=gg["chain_id"].unique(); rng.shuffle(ch); h=len(ch)//2
                    s1=gg[gg["chain_id"].isin(ch[:h])]; s2=gg[gg["chain_id"].isin(ch[h:])]
                    a,b=s1["seconds"].sum(),s2["seconds"].sum()
                    if a>0 and b>0: A[pid]=s1[col].sum()/a; B[pid]=s2[col].sum()/b
                k=list(A); rr.append(spearmanr([A[i] for i in k],[B[i] for i in k]).statistic)
            out[ax]=(np.mean(rr),np.std(rr))
        else:
            A,B={},{}
            for pid,gg in elig.groupby("player_id"):
                mids=sorted(gg["match_id"].unique())
                o=gg[gg["match_id"].isin(mids[::2])]; e=gg[gg["match_id"].isin(mids[1::2])]
                a,b=o["seconds"].sum(),e["seconds"].sum()
                if a>0 and b>0: A[pid]=o[col].sum()/a; B[pid]=e[col].sum()/b
            k=list(A); out[ax]=(spearmanr([A[i] for i in k],[B[i] for i in k]).statistic,0)
    return out
sh_soa=split_half("soa"); sh_game=split_half("game")
n_elig=(ps.groupby("player_id")["chain_id"].nunique()>=10).sum()
print(f"elegíveis (>=10 SOAs): {n_elig}")
print(f"{'Eixo':<12}{'por SOA':>16}{'por jogo':>10}")
for ax in AXES:
    print(f"  {ax:<12}{sh_soa[ax][0]:.3f} ± {sh_soa[ax][1]:.3f}      {sh_game[ax][0]:.3f}")

# ── TABELA 3 — desfecho de equipe + Bonferroni ─────────────────────────────
sec("TABELA 3 — desfecho de equipe (n=20) + Bonferroni")
xga=pd.read_parquet(f"{ROOT}/data/processed/xga_team_v2.parquet")
xga["gols_sof_jogo"]=xga["goals_conceded"]/xga["jogos"]; n2=xga.set_index("team")
rows=[]
for club,gg in line.groupby("club"):
    if club in n2.index:
        rows.append({"club":club,**{ax:gg[c+"_per_sec"].mean() for ax,c in AXES.items()},
                     "gols":n2.loc[club,"gols_sof_jogo"],"xga":n2.loc[club,"xga_per_game"]})
td=pd.DataFrame(rows); print(f"times: {len(td)}")
print(f"{'Eixo':<12}{'r(gols)':>9}{'p':>7}{'Bonf':>7}{'r(xGA)':>9}{'p':>7}{'Bonf':>7}")
for ax in AXES:
    rg,pg=pearsonr(td[ax],td["gols"]); rx,px=pearsonr(td[ax],td["xga"])
    print(f"  {ax:<12}{rg:>+9.2f}{pg:>7.3f}{min(pg*6,1):>7.3f}{rx:>+9.2f}{px:>7.3f}{min(px*6,1):>7.3f}")

# ── R² por time+posição ────────────────────────────────────────────────────
sec("§4.2 — variância explicada por TIME+POSIÇÃO (R²)")
import statsmodels.formula.api as smf
for ax,col in AXES.items():
    d=line[[col+"_per_sec","club","pos_group"]].dropna().rename(columns={col+"_per_sec":"y"})
    r2=smf.ols("y ~ C(club)+C(pos_group)",data=d).fit().rsquared
    r2p=smf.ols("y ~ C(pos_group)",data=d).fit().rsquared
    print(f"  {ax:<12} R²(time+pos)={r2:.3f}  só_pos={r2p:.3f}")

# ── matriz de correlação (intra-família) ───────────────────────────────────
sec("§3.8 — matriz de correlação dos 3 eixos (global vs intra-família)")
A={"cont":"dei_cont_per_sec","occ":"dei_occ_per_sec","disc":"dei_disc_v2_per_sec"}
print(f"{'par':<12}{'global':>8}{'CB':>8}{'FB':>8}{'Meio':>8}")
for x,y in [("cont","occ"),("cont","disc"),("occ","disc")]:
    vals=[rho(A[x],A[y],line)]+[rho(A[x],A[y],line[line.fam==f]) for f in ["CB","FB","Meio"]]
    print(f"  {x+'x'+y:<10}"+"".join(f"{v:>8.2f}" for v in vals))

# ── LB/RB ───────────────────────────────────────────────────────────────────
sec("Parecer 4 — LB/RB (dei_occ)")
for p in ["LB","RB","LCB","RCB"]:
    s=line[line.pos==p]["dei_occ_per_sec"].dropna()
    if len(s): print(f"  {p:4s} n={len(s):2d} média={s.mean():.4f}")
print(f"\n[analise_final concluída — τ={TAU}, >{MINGAMES} jogos]")

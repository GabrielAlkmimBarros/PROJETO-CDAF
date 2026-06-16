#!/usr/bin/env python3
"""build_xg_v2.py — modelo de xG ajustado nos próprios dados (PL 2024-25).

Replica a metodologia do notebook aula_04_plot_xGModelFit.ipynb (Friends of
Tracking): regressão logística sobre a geometria da finalização.

    Goal ~ Angle + Distance + Angle*Distance + Distance²

Coordenadas: campo em metros, ataque orientado para x alto; gol em
(GOAL_X, GOAL_Y), largura 7.32 m. Pênaltis recebem xG fixo = 0.80 e ficam fora
do ajuste (posição fixa distorceria o modelo geométrico).

Saídas:
    data/processed/xg_shots_v2.parquet   — uma linha por finalização, com xG
    data/processed/xga_team_v2.parquet    — xG sofrido (xGA) por equipe/temporada

Execute (da raiz do projeto):
    python src/build_xg_v2.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

PROC          = Path("data/processed")
ACTIONS_FILE  = PROC / "actions_v2.parquet"
META_DIR      = Path("data/dados_drive")

GOAL_X, GOAL_Y = 105.0, 34.0   # centro do gol atacado (campo 105×68)
GOAL_WIDTH     = 7.32
PEN_XG         = 0.80          # xG fixo para pênaltis


# ── geometria ─────────────────────────────────────────────────────────────────
def add_geometry(shots: pd.DataFrame) -> pd.DataFrame:
    X = GOAL_X - shots["x"]              # distância até a linha do gol
    C = (shots["y"] - GOAL_Y).abs()     # afastamento do centro
    shots = shots.copy()
    shots["Distance"] = np.sqrt(X**2 + C**2)
    half = GOAL_WIDTH / 2.0
    ang = np.arctan(GOAL_WIDTH * X / (X**2 + C**2 - half**2))
    shots["Angle"] = np.where(ang > 0, ang, ang + np.pi)
    shots["AD"] = shots["Angle"] * shots["Distance"]
    shots["D2"] = shots["Distance"] ** 2
    return shots


# ── métricas de avaliação ────────────────────────────────────────────────────
def brier(y, p):     return float(np.mean((p - y) ** 2))
def logloss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
def roc_auc(y, p):
    # AUC = P(score_gol > score_não-gol) via Mann-Whitney
    y = np.asarray(y); p = np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
def mcfadden(model, null): return float(1 - model.llf / null.llf)


# ── mapeamento jogo → (home_id, away_id) ─────────────────────────────────────
def match_team_map() -> dict[int, tuple[int, int]]:
    out = {}
    for p in META_DIR.iterdir():
        mf = p / "metadata.json"
        if not mf.exists():
            continue
        meta = json.load(open(mf))
        out[int(p.name)] = (int(meta["homeTeam"]["id"]), int(meta["awayTeam"]["id"]))
    return out


def main():
    a = pd.read_parquet(ACTIONS_FILE)
    shots = a[a["action_type"] == "shot"].copy()
    shots = shots.dropna(subset=["x", "y"])
    shots["Goal"] = shots["goal"].astype(int)
    print(f"Finalizações: {len(shots):,} | gols: {int(shots['Goal'].sum()):,} "
          f"| conversão: {shots['Goal'].mean():.3f}")

    is_pen = shots["setpiece_type"] == "P"
    print(f"Pênaltis (xG={PEN_XG} fixo): {int(is_pen.sum())}")

    fit_df = add_geometry(shots[~is_pen])

    # ── ajuste logístico ──────────────────────────────────────────────────────
    model = smf.glm("Goal ~ Angle + Distance + AD + D2",
                    data=fit_df, family=sm.families.Binomial()).fit()
    null  = smf.glm("Goal ~ 1", data=fit_df, family=sm.families.Binomial()).fit()
    print("\n── Coeficientes ──")
    print(model.params.to_string())

    fit_df["xG"] = model.predict(fit_df)
    y, p = fit_df["Goal"].values, fit_df["xG"].values
    print("\n── Avaliação (in-sample, finalizações não-pênalti) ──")
    print(f"  ROC AUC      : {roc_auc(y, p):.4f}")
    print(f"  Brier Score  : {brier(y, p):.4f}")
    print(f"  Log Loss     : {logloss(y, p):.4f}")
    print(f"  McFadden R²  : {mcfadden(model, null):.4f}")
    print(f"  Σ xG = {p.sum():.1f}  vs  gols reais = {int(y.sum())}  "
          f"(calibração: {p.sum()/max(y.sum(),1):.3f})")

    # ── xG por finalização (todas, com pênaltis) ──────────────────────────────
    shots = add_geometry(shots)
    shots["xG"] = model.predict(shots)
    shots.loc[is_pen, "xG"] = PEN_XG

    cols = ["match_id", "team_id", "player_name", "x", "y", "Distance", "Angle",
            "Goal", "setpiece_type", "xG"]
    shots[cols].to_parquet(PROC / "xg_shots_v2.parquet", index=False)
    print(f"\nSalvo: {PROC/'xg_shots_v2.parquet'}  ({len(shots):,} finalizações)")

    # ── xGA por equipe: gol sofrido = finalização do ADVERSÁRIO ───────────────
    tmap = match_team_map()
    def defending_team(row):
        pair = tmap.get(int(row["match_id"]))
        if pair is None:
            return np.nan
        h, aw = pair
        return aw if int(row["team_id"]) == h else h
    shots["def_team_id"] = shots.apply(defending_team, axis=1)

    # nome da equipe (id → nome) via metadata
    id_to_name = {}
    for p in META_DIR.iterdir():
        mf = p / "metadata.json"
        if not mf.exists():
            continue
        meta = json.load(open(mf))
        for side in ("homeTeam", "awayTeam"):
            id_to_name[int(meta[side]["id"])] = meta[side]["name"]

    xga = (shots.dropna(subset=["def_team_id"])
                .groupby("def_team_id")
                .agg(xga_total=("xG", "sum"),
                     shots_faced=("xG", "size"),
                     goals_conceded=("Goal", "sum"))
                .reset_index())
    xga["def_team_id"] = xga["def_team_id"].astype(int)
    xga["team"]   = xga["def_team_id"].map(id_to_name)
    # jogos por equipe (para xGA por jogo)
    jogos = {}
    for mid, (h, aw) in tmap.items():
        for t in (h, aw):
            jogos[t] = jogos.get(t, 0) + 1
    xga["jogos"]        = xga["def_team_id"].map(jogos)
    xga["xga_per_game"] = xga["xga_total"] / xga["jogos"]
    xga = xga.sort_values("xga_per_game").reset_index(drop=True)

    xga.to_parquet(PROC / "xga_team_v2.parquet", index=False)
    print(f"Salvo: {PROC/'xga_team_v2.parquet'}  ({len(xga)} equipes)")
    print("\n── xGA por equipe (xG sofrido por jogo) ──")
    show = xga[["team", "jogos", "shots_faced", "goals_conceded",
                "xga_total", "xga_per_game"]].copy()
    show["xga_total"]    = show["xga_total"].round(1)
    show["xga_per_game"] = show["xga_per_game"].round(3)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()

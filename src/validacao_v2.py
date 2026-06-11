#!/usr/bin/env python3
"""validacao_v2.py — Validação do DEI v2 (skeleton para artigo CDAF/UFMG).

Análises:
  1. Split-half reliability — Spearman entre duas metades aleatórias de SOAs por
     jogador (N_SPLITS iterações, média ± DP).  Testa estabilidade intra-temporada.
  2. Regressão de desfecho — DEI de equipe por jogo vs gols sofridos (OLS, β, R², p).
     Com ≥15 jogos proto é indicativo; requer temporada completa para inferência.
  3. Tabelas — top-15 defensores por dei_cont_per_sec, ranking de equipes,
     resumo de validação.

Fontes de dados:
  --source proto  (padrão): lê results/dei_per_soa/*.parquet (amostra 15 jogos)
  --source season          : lê data/processed/dei_v2_season.parquet  (temporada)

Execute:
    python src/validacao_v2.py
    python src/validacao_v2.py --source season --n-splits 200
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    import statsmodels.api as sm
    HAS_SM = True
except ImportError:
    HAS_SM = False

# ── Caminhos ─────────────────────────────────────────────────────────────────
ROOT         = Path(".")
PER_SOA_DIR  = ROOT / "results" / "dei_per_soa"
SEASON_FILE  = ROOT / "data" / "processed" / "dei_v2_season.parquet"
ACTIONS_FILE = ROOT / "data" / "processed" / "actions_v2.parquet"
META_DIR     = ROOT / "data" / "dados_drive"

# ── Parâmetros ────────────────────────────────────────────────────────────────
N_SPLITS     = 100    # iterações de split-half
MIN_CHAINS   = 10     # mínimo de chains por jogador para split-half
MIN_SOAS     = 30     # mínimo de SOAs por jogador para tabelas

METRICS = [
    "dei_cont", "dei_credit", "dei_debit", "dei_zone", "dei_supr",
    "dei_supr_g2", "dei_full", "dei_full_top", "dei_pc_only",
    "dei_xt_only", "dei_disc_v2",
]
FUSION_METRICS = ["dei_cont", "dei_zone", "dei_supr", "dei_supr_g2", "dei_full_top"]

POS_GROUP = {
    "RCB": "CB", "LCB": "CB", "MCB": "CB", "CB": "CB",
    "RB": "FB", "LB": "FB", "RWB": "FB", "LWB": "FB",
    "LW": "W",  "RW": "W",  "LM": "W",  "RM": "W",
    "DM": "DM", "CM": "CM", "AM": "AM", "CF": "CF", "GK": "GK",
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def sep(title="", w=72):
    if title:
        print(f"\n{'─'*4} {title} {'─'*(max(0, w - 6 - len(title)))}")
    else:
        print("─" * w)


def spearman_r(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    return float(spearmanr(a[mask], b[mask]).statistic)


# ── CARGA DE DADOS ────────────────────────────────────────────────────────────
def load_per_soa_proto() -> pd.DataFrame:
    files = sorted(PER_SOA_DIR.glob("*.parquet"))
    if not files:
        sys.exit(f"ERRO: nenhum arquivo em {PER_SOA_DIR}. Rode proto_ablation.py primeiro.")
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    print(f"  Proto: {len(files)} jogos | {len(df):,} linhas per-SOA "
          f"| {df['match_id'].nunique()} matches | {df['player_id'].nunique()} jogadores")
    return df


def load_season() -> pd.DataFrame:
    if not SEASON_FILE.exists():
        sys.exit(f"ERRO: {SEASON_FILE} não existe. Rode dei_runner_v2.py --merge primeiro.")
    df = pd.read_parquet(SEASON_FILE)
    print(f"  Season: {len(df):,} jogadores | {df['n_soas'].sum():,.0f} SOAs")
    return df


def load_match_results() -> pd.DataFrame:
    """Gols concedidos por equipe por jogo, derivado de actions_v2."""
    actions = pd.read_parquet(ACTIONS_FILE, columns=["match_id", "team_id", "goal"])
    scored  = (
        actions[actions["goal"] == True]
        .groupby(["match_id", "team_id"])
        .size()
        .reset_index(name="goals_scored")
    )
    # todos os matches × teams que aparecem nas actions
    all_teams = (
        actions.groupby(["match_id", "team_id"])
        .size()
        .reset_index(drop=True)
    )
    all_mt = actions[["match_id", "team_id"]].drop_duplicates()
    merged = all_mt.merge(scored, on=["match_id", "team_id"], how="left")
    merged["goals_scored"] = merged["goals_scored"].fillna(0).astype(int)

    # goals_conceded = goals_scored do adversário no mesmo jogo
    opp = (
        merged.groupby("match_id")["goals_scored"]
        .sum()
        .reset_index(name="total_goals")
    )
    merged = merged.merge(opp, on="match_id")
    merged["goals_conceded"] = merged["total_goals"] - merged["goals_scored"]
    return merged[["match_id", "team_id", "goals_scored", "goals_conceded"]]


def build_team_name_map() -> dict[str, int]:
    """Mapeia nome de equipe → team_id usando metadata.json."""
    name_to_id: dict[str, int] = {}
    for p in META_DIR.iterdir():
        meta_f = p / "metadata.json"
        if not meta_f.exists():
            continue
        meta = json.load(open(meta_f))
        for side in ("homeTeam", "awayTeam"):
            t = meta[side]
            name_to_id[t["name"]] = int(t["id"])
    return name_to_id


# ── ANÁLISE 1: SPLIT-HALF RELIABILITY ────────────────────────────────────────
def split_half_reliability(
    per_soa: pd.DataFrame,
    n_splits: int = N_SPLITS,
    min_chains: int = MIN_CHAINS,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Para cada iteração:
      - divide aleatoriamente as chains de cada jogador em A e B
      - soma cada métrica em A e B
      - computa Spearman(A, B) para cada métrica
    Retorna DataFrame com mean/std de ρ por métrica.
    """
    rng = np.random.default_rng(seed)
    # apenas jogadores com n_chains suficiente
    player_chains = per_soa.groupby("player_id")["chain_id"].nunique()
    eligible = player_chains[player_chains >= min_chains].index
    sub = per_soa[per_soa["player_id"].isin(eligible)].copy()

    if len(eligible) < 5:
        print(f"  Apenas {len(eligible)} jogadores elegíveis (mín_chains={min_chains}). "
              f"Aumentando n de jogos resolveria isso.")
        return pd.DataFrame()

    print(f"  Jogadores elegíveis: {len(eligible)}  (≥{min_chains} chains cada)")

    results: dict[str, list[float]] = {m: [] for m in METRICS}

    for _ in range(n_splits):
        rows_A, rows_B = [], []
        for pid, grp in sub.groupby("player_id"):
            chains = grp["chain_id"].unique()
            rng.shuffle(chains)
            half = len(chains) // 2
            mask_A = grp["chain_id"].isin(chains[:half])
            rows_A.append(grp[mask_A][["player_id"] + METRICS].assign(_pid=pid))
            rows_B.append(grp[~mask_A][["player_id"] + METRICS].assign(_pid=pid))

        agg_A = pd.concat(rows_A).groupby("player_id")[METRICS].sum()
        agg_B = pd.concat(rows_B).groupby("player_id")[METRICS].sum()
        common = agg_A.index.intersection(agg_B.index)
        a_vals = agg_A.loc[common]
        b_vals = agg_B.loc[common]

        for m in METRICS:
            results[m].append(spearman_r(a_vals[m].values, b_vals[m].values))

    rows = []
    for m in METRICS:
        vals = np.array([v for v in results[m] if np.isfinite(v)])
        rows.append({
            "metric": m,
            "rho_mean": float(np.mean(vals)) if len(vals) else np.nan,
            "rho_std":  float(np.std(vals))  if len(vals) else np.nan,
            "n_valid":  len(vals),
        })
    return pd.DataFrame(rows)


# ── ANÁLISE 2: REGRESSÃO DE DESFECHO ─────────────────────────────────────────
def outcome_regression(
    per_soa: pd.DataFrame,
    results_df: pd.DataFrame,
    name_map: dict[str, int],
) -> pd.DataFrame:
    """
    Agrega DEI por (match_id, def_team), junta com gols sofridos,
    roda OLS dei_X_per_match ~ goals_conceded para cada métrica de fusão.
    """
    # Mapeia def_team (string) → team_id
    per_soa = per_soa.copy()
    per_soa["def_team_id"] = per_soa["def_team"].map(name_map)
    unmapped = per_soa["def_team_id"].isna().sum()
    if unmapped > 0:
        missing = per_soa[per_soa["def_team_id"].isna()]["def_team"].unique()
        print(f"  Aviso: {unmapped} linhas sem mapeamento de equipe: {missing}")

    # Agrega DEI por (match, def_team) — média por SOA (sem distorção por n_players)
    # Primeiro colapsa para 1 linha por (match, chain, def_team), depois agrega
    chain_level = (
        per_soa.dropna(subset=["def_team_id"])
        .groupby(["match_id", "chain_id", "def_team_id"])[METRICS]
        .sum()  # soma sobre jogadores da defesa na chain
        .reset_index()
    )
    match_def = (
        chain_level.groupby(["match_id", "def_team_id"])[METRICS]
        .mean()  # média das chains no jogo
        .reset_index()
    )
    match_def["def_team_id"] = match_def["def_team_id"].astype(int)

    # Junta com gols sofridos
    joined = match_def.merge(
        results_df.rename(columns={"team_id": "def_team_id"}),
        on=["match_id", "def_team_id"],
        how="inner",
    )
    n_obs = len(joined)
    print(f"  Observações (match×equipe): {n_obs}")
    if n_obs < 5:
        print("  Observações insuficientes para regressão significativa.")
        return pd.DataFrame()

    reg_rows = []
    for m in FUSION_METRICS:
        y = joined["goals_conceded"].values.astype(float)
        x = joined[m].values.astype(float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 5:
            reg_rows.append({"metric": m, "beta": np.nan, "r2": np.nan, "p": np.nan, "n": int(mask.sum())})
            continue
        if HAS_SM:
            X = sm.add_constant(x[mask])
            model = sm.OLS(y[mask], X).fit()
            beta = float(model.params[1])
            r2   = float(model.rsquared)
            p    = float(model.pvalues[1])
        else:
            # fallback: np.polyfit
            coeffs = np.polyfit(x[mask], y[mask], 1)
            beta = float(coeffs[0])
            r2   = float(np.corrcoef(x[mask], y[mask])[0, 1] ** 2)
            p    = np.nan
        reg_rows.append({"metric": m, "beta": beta, "r2": r2, "p": p, "n": int(mask.sum())})
    return pd.DataFrame(reg_rows)


# ── ANÁLISE 3: TABELAS ────────────────────────────────────────────────────────
def aggregate_players(per_soa: pd.DataFrame, min_soas: int = MIN_SOAS) -> pd.DataFrame:
    """Agrega per-SOA para nível de jogador (somando métricas + seconds)."""
    g = per_soa.groupby("player_id")
    agg = g[METRICS + ["seconds"]].sum()
    agg["n_soas"]    = g["chain_id"].nunique()
    agg["n_matches"] = g["match_id"].nunique()
    agg["name"]      = g["name"].first()
    agg["pos"]       = g["pos"].apply(lambda s: s.value_counts().index[0])
    agg["def_team"]  = g["def_team"].apply(lambda s: s.value_counts().index[0])
    agg["pos_group"] = agg["pos"].map(POS_GROUP).fillna("OTHER")
    agg = agg[agg["n_soas"] >= min_soas].copy()
    for m in METRICS:
        agg[f"{m}_per_sec"] = agg[m] / agg["seconds"].replace(0, np.nan)
    return agg.reset_index()


def print_top_defenders(agg: pd.DataFrame, metric: str = "dei_cont_per_sec", n: int = 15):
    sep(f"Top {n} defensores por {metric}")
    col_per_sec = f"{metric}" if metric.endswith("_per_sec") else f"{metric}_per_sec"
    top = agg.nlargest(n, col_per_sec)[
        ["name", "def_team", "pos", "n_soas", "n_matches", col_per_sec]
    ].reset_index(drop=True)
    top.index += 1
    top[col_per_sec] = top[col_per_sec].map(lambda v: f"{v:+.5f}")
    print(top.to_string())


def print_team_ranking(per_soa: pd.DataFrame, metric: str = "dei_cont"):
    sep(f"Ranking de equipes (mediana de {metric} por chain)")
    team_chain = (
        per_soa.groupby(["def_team", "chain_id"])[metric]
        .sum()
        .reset_index()
    )
    ranking = (
        team_chain.groupby("def_team")[metric]
        .median()
        .sort_values()
        .reset_index()
    )
    ranking.index += 1
    ranking[metric] = ranking[metric].map(lambda v: f"{v:+.5f}")
    print(ranking.rename(columns={metric: f"{metric}_mediana"}).to_string())


def print_split_half_table(sh: pd.DataFrame):
    sep("Split-half reliability (Spearman médio ± DP)")
    print(f"  {'Métrica':<22}  {'ρ médio':>10}  {'± DP':>8}  {'n válido':>9}")
    print("  " + "-" * 56)
    for _, row in sh.iterrows():
        m    = row["metric"]
        mean = row["rho_mean"]
        std  = row["rho_std"]
        nv   = int(row["n_valid"])
        flag = " ✓" if np.isfinite(mean) and mean >= 0.70 else ("  " if np.isnan(mean) else " ✗")
        print(f"  {m:<22}  {mean:>+10.4f}  {std:>8.4f}{flag}  {nv:>9}")
    print(f"  Critério de referência: ρ ≥ 0.70 considerado adequado.")


def print_regression_table(reg: pd.DataFrame, n_matches: int):
    sep(f"Regressão de desfecho: DEI de equipe vs gols sofridos  (N={n_matches} partidas)")
    if reg.empty:
        print("  Dados insuficientes.")
        return
    print(f"  {'Métrica':<22}  {'β':>8}  {'R²':>8}  {'p':>10}  {'n':>6}")
    print("  " + "-" * 62)
    for _, row in reg.iterrows():
        b  = row["beta"]
        r2 = row["r2"]
        p  = row["p"]
        n  = int(row["n"])
        b_str  = f"{b:>+8.4f}" if np.isfinite(b)  else f"{'NaN':>8}"
        r2_str = f"{r2:>8.4f}"  if np.isfinite(r2) else f"{'NaN':>8}"
        p_str  = f"{p:>10.4f}"  if np.isfinite(p)  else f"{'NaN':>10}"
        flag = " ✓" if (np.isfinite(b) and b < 0 and np.isfinite(p) and p < 0.10) else "  "
        print(f"  {row['metric']:<22}  {b_str}  {r2_str}  {p_str}{flag}  {n:>6}")
    print("  Esperado: β < 0 (DEI maior → menos gols sofridos).  p < 0.10 com N pequeno.")
    if n_matches < 30:
        print(f"  ⚠ N={n_matches} partidas — resultado indicativo; usar temporada completa para inferência.")


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",    choices=["proto", "season"], default="proto")
    parser.add_argument("--n-splits",  type=int, default=N_SPLITS,
                        help=f"Iterações do split-half (padrão {N_SPLITS})")
    parser.add_argument("--min-chains", type=int, default=MIN_CHAINS,
                        help=f"Mínimo de chains por jogador para split-half (padrão {MIN_CHAINS})")
    parser.add_argument("--min-soas",  type=int, default=MIN_SOAS,
                        help=f"Mínimo de SOAs por jogador para tabelas (padrão {MIN_SOAS})")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    print("=" * 72)
    print("VALIDACAO_V2 — validação do DEI v2")
    print(f"  fonte={args.source} | n_splits={args.n_splits} | seed={args.seed}")
    print("=" * 72)

    # ── Carga ──────────────────────────────────────────────────────────────────
    print("\nCarregando dados ...")
    if args.source == "proto":
        per_soa = load_per_soa_proto()
    else:
        # season: o merged já tem agregação por jogador, não por SOA
        # neste modo, split-half e regressão não estão disponíveis
        season_df = load_season()
        sep("Tabelas (fonte: temporada completa)")
        print_top_defenders(season_df, metric="dei_cont_per_sec", n=15)
        print_top_defenders(season_df, metric="dei_supr_g2_per_sec", n=15)
        print("\n  Ranking de equipes e validação split-half requerem --source proto.")
        return

    results_df = load_match_results()
    name_map   = build_team_name_map()

    n_matches = per_soa["match_id"].nunique()

    # ── Análise 1: split-half ─────────────────────────────────────────────────
    sep("Análise 1 — Split-half reliability")
    print(f"  N_splits={args.n_splits}  min_chains={args.min_chains}  seed={args.seed}")
    sh = split_half_reliability(
        per_soa, n_splits=args.n_splits,
        min_chains=args.min_chains, seed=args.seed,
    )
    if not sh.empty:
        print_split_half_table(sh)

    # ── Análise 2: regressão de desfecho ──────────────────────────────────────
    sep("Análise 2 — Regressão de desfecho")
    reg = outcome_regression(per_soa, results_df, name_map)
    print_regression_table(reg, n_matches)

    # ── Análise 3: tabelas ────────────────────────────────────────────────────
    sep("Análise 3 — Tabelas")
    agg = aggregate_players(per_soa, min_soas=args.min_soas)
    print(f"  Jogadores com ≥{args.min_soas} SOAs: {len(agg)}")

    print_top_defenders(agg, metric="dei_cont_per_sec", n=15)
    print_top_defenders(agg, metric="dei_supr_g2_per_sec", n=15)
    print_team_ranking(per_soa, metric="dei_cont")

    print()
    sep("CONCLUÍDO")
    print("=" * 72)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""build_chains_v2.py — chains v2 com end_time corrigido e soa_weight.

Execute a partir da raiz do projeto (após build_xt_v2.py):
    python src/build_chains_v2.py

Mudanças em relação ao soa.ipynb (artefatos v1 não são sobrescritos):
  • end_time da chain = max(end_time das ações) — inclui a duração da última ação
  • soa_weight = clip(delta_xt_sum, 0, None) — peso contínuo para cada chain
  • is_soa mantida com τ=0.015 para comparabilidade com v1
  • Diagnóstico: distribuição de duração antes/depois + nova escala de delta_xt_sum
    com sugestão de τ que preserve a mesma fração de SOAs do v1
  • Salva data/processed/chains_OUT_v2.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ── Caminhos e parâmetros ─────────────────────────────────────────────────────
PROCESSED_DIR = Path("data/processed")
TAU_DEFAULT   = 0.015
TAU_GRID      = [0.005, 0.008, 0.010, 0.012, 0.015, 0.018, 0.020, 0.025, 0.030]


def build_chains(df: pd.DataFrame, break_on_out: bool) -> pd.DataFrame:
    """Detecta possession chains e agrega métricas.

    break_on_out=True reproduz a lógica da variante COM OUT do soa.ipynb.
    """
    df = df.sort_values(["match_id", "period", "start_time"]).copy()

    prev_action = df.groupby("match_id")["action_type"].shift()
    poss_change = (
        (df["match_id"] != df["match_id"].shift())
        | (df["period"]   != df["period"].shift())
        | (df["team_id"] != df.groupby(["match_id", "period"])["team_id"].shift())
        | (df["action_type"] == "break")
        | (prev_action == "break")
    )
    if break_on_out:
        poss_change = poss_change | (df["action_type"] == "out")

    df["poss_change"] = poss_change.astype(int)
    df["chain_id"]    = df["poss_change"].cumsum()

    n_breaks = int((df["action_type"] == "break").sum())
    df = df[df["action_type"] != "break"].reset_index(drop=True)
    if break_on_out:
        df = df[df["action_type"] != "out"].reset_index(drop=True)

    chains = (
        df.groupby(["match_id", "chain_id"])
          .agg(
              team_id       = ("team_id", "first"),
              period        = ("period", "first"),
              start_time    = ("start_time", "min"),
              end_time      = ("end_time", "max"),       # usa end_time real das ações
              n_actions     = ("action_type", "size"),
              n_passes      = ("action_type", lambda s: (s == "pass").sum()),
              delta_xt_sum  = ("delta_xt", "sum"),
              ended_in_shot = ("action_type", lambda s: (s == "shot").any()),
              ended_in_goal = ("goal", "any"),
              x             = ("x", "first"),
              y             = ("y", "first"),
              x_end         = ("x", "last"),
              y_end         = ("y", "last"),
              setpiece_type = ("setpiece_type", "first"),
          )
          .reset_index()
    )
    chains["duration"] = chains["end_time"] - chains["start_time"]

    # Remove escanteios
    n_before = len(chains)
    chains = chains[chains["setpiece_type"] != "C"].reset_index(drop=True)
    print(f"  Chains de escanteio removidas: {n_before - len(chains):,}")
    print(f"  Chains totais: {len(chains):,}")
    return chains


def suggest_tau(chains: pd.DataFrame, target_frac: float) -> float:
    """Retorna o τ que captura target_frac das chains como SOA."""
    q = 1.0 - target_frac
    tau = float(np.quantile(chains["delta_xt_sum"], q))
    return max(tau, 0.0)


def print_duration_stats(chains_v1: pd.DataFrame, chains_v2: pd.DataFrame) -> None:
    print("\n── Distribuição de duração das chains (antes/depois do end_time fix) ──")
    print(f"{'Métrica':<30} {'v1 (start_time max)':>22} {'v2 (end_time max)':>22}")
    print("-" * 76)
    stats = ["mean", "std", "min", "25%", "50%", "75%", "max"]
    d1 = chains_v1["duration"].describe()
    d2 = chains_v2["duration"].describe()
    for s in stats:
        print(f"  {s:<28} {d1[s]:>22.2f} {d2[s]:>22.2f}")
    delta_mean = d2["mean"] - d1["mean"]
    print(f"\n  Δ duração média: {delta_mean:+.2f}s  ({100*delta_mean/d1['mean']:+.1f}%)")


def print_delta_xt_stats(chains_v1: pd.DataFrame, chains_v2: pd.DataFrame,
                         tau: float, target_frac: float, suggested_tau: float) -> None:
    print("\n── Distribuição de delta_xt_sum (grid 8×12 v1 vs grid 16×12 v2) ──")
    print(f"{'Métrica':<30} {'v1 (8×12)':>20} {'v2 (16×12)':>20}")
    print("-" * 72)
    stats = ["mean", "std", "25%", "50%", "75%", "90%", "95%", "max"]
    d1 = chains_v1["delta_xt_sum"].describe(percentiles=[.25,.5,.75,.9,.95])
    d2 = chains_v2["delta_xt_sum"].describe(percentiles=[.25,.5,.75,.9,.95])
    for s in stats:
        if s in d1:
            print(f"  {s:<28} {d1[s]:>20.5f} {d2[s]:>20.5f}")

    soas_v1 = int((chains_v1["delta_xt_sum"] > tau).sum())
    soas_v2 = int((chains_v2["delta_xt_sum"] > tau).sum())
    frac_v1 = soas_v1 / len(chains_v1)
    frac_v2_same_tau = soas_v2 / len(chains_v2)
    soas_v2_suggested = int((chains_v2["delta_xt_sum"] > suggested_tau).sum())

    print(f"\n  τ = {tau}")
    print(f"    SOAs v1 : {soas_v1:,}  ({100*frac_v1:.1f}% das chains)")
    print(f"    SOAs v2 com mesmo τ: {soas_v2:,}  ({100*frac_v2_same_tau:.1f}% das chains)")
    print(f"\n  τ sugerido para manter {100*target_frac:.1f}% das chains como SOA: {suggested_tau:.5f}")
    print(f"    SOAs v2 com τ sugerido: {soas_v2_suggested:,}  "
          f"({100*soas_v2_suggested/len(chains_v2):.1f}% das chains)")


def main():
    # ── Carregar artefatos v2 ─────────────────────────────────────────────────
    print("Carregando actions_v2.parquet e actions_OUT_v2.parquet ...")
    actions     = pd.read_parquet(PROCESSED_DIR / "actions_v2.parquet")
    actions_out = pd.read_parquet(PROCESSED_DIR / "actions_OUT_v2.parquet")
    print(f"  actions_v2    : {len(actions):,} linhas")
    print(f"  actions_OUT_v2: {len(actions_out):,} linhas")

    # ── Carregar chains v1 para diagnóstico comparativo ───────────────────────
    chains_v1 = None
    try:
        chains_v1 = pd.read_parquet(PROCESSED_DIR / "chains_OUT.parquet")
        print(f"\nchains_OUT v1 carregado: {len(chains_v1):,} chains")
    except FileNotFoundError:
        print("\nchains_OUT v1 não encontrado, pulando diagnósticos comparativos.")

    # ── Construir chains v2 (variante COM OUT) ────────────────────────────────
    print("\n=== Construindo chains_OUT_v2 ===")
    chains_v2 = build_chains(actions_out, break_on_out=True)

    # Adicionar is_soa e soa_weight
    chains_v2["is_soa"]     = chains_v2["delta_xt_sum"] > TAU_DEFAULT
    chains_v2["soa_weight"] = chains_v2["delta_xt_sum"].clip(lower=0)

    soas_v2 = int(chains_v2["is_soa"].sum())
    print(f"  SOAs (τ={TAU_DEFAULT}): {soas_v2:,}")

    # ── Diagnósticos ──────────────────────────────────────────────────────────
    if chains_v1 is not None:
        print_duration_stats(chains_v1, chains_v2)

        target_frac   = chains_v1["is_soa"].mean()   # fração original de SOAs
        suggested_tau = suggest_tau(chains_v2, target_frac)
        print_delta_xt_stats(chains_v1, chains_v2, TAU_DEFAULT, target_frac, suggested_tau)

    # Tabela de sensibilidade ao τ (v2)
    print("\n── Sensibilidade ao τ (chains v2) ──")
    print(f"  {'τ':>8}  {'SOAs':>8}  {'% chains':>10}  {'% gols':>10}")
    n_goals = int(chains_v2["ended_in_goal"].sum())
    for tau in TAU_GRID:
        mask  = chains_v2["delta_xt_sum"] > tau
        nsoa  = int(mask.sum())
        pct_c = 100 * nsoa / len(chains_v2)
        pct_g = 100 * int((mask & chains_v2["ended_in_goal"]).sum()) / n_goals if n_goals else 0
        print(f"  {tau:>8.3f}  {nsoa:>8,}  {pct_c:>10.2f}%  {pct_g:>10.2f}%")

    # soa_weight stats
    print("\n── soa_weight (clip(delta_xt_sum, 0, None)) ──")
    print(chains_v2.loc[chains_v2["is_soa"], "soa_weight"].describe().round(5).to_string())

    # ── Salvar ────────────────────────────────────────────────────────────────
    out_path = PROCESSED_DIR / "chains_OUT_v2.parquet"
    chains_v2.to_parquet(out_path, index=False)
    print(f"\nSalvo: {out_path}  ({len(chains_v2):,} chains, {soas_v2:,} SOAs)")
    print(f"Colunas: {list(chains_v2.columns)}")
    print("\nConcluído.")


if __name__ == "__main__":
    main()

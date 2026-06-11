#!/usr/bin/env python3
"""proto_ablation.py — Gate de protótipo da Fase 3 (DEI v2).

Roda o runner v2 em N=15 jogos estratificados (Arsenal/Liverpool = linha alta;
Southampton/Nottingham Forest = bloco baixo), agrega por jogador e imprime:
  1. Matriz de correlação de Spearman entre todas as variantes _per_sec
  2. Número-gate: ρ(fusão nova, dei_pc_only_per_sec) — aprovação se ≥1 fusão < 0.85
  3. Razão GK/CB (mediana) por variante
  4. Checagens de integridade:
       a) Σseconds vs duração das SOAs
       b) dei_cont == dei_credit − dei_debit
       c) ausência de NaN/inf
       d) ρ(dei_full_v1, dei_full_v2) nos mesmos jogos (sanidade, não igualdade)
  5. VEREDITO e encerra.

A rodada completa da temporada NÃO é executada — os comandos são apenas impressos.

Execute a partir da raiz do projeto:
    python src/proto_ablation.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── Carregar runner v2 ────────────────────────────────────────────────────────
_spec = importlib.util.spec_from_file_location("deiv2", "src/dei_runner_v2.py")
deiv2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(deiv2)

# ── Amostra estratificada (15 jogos) ─────────────────────────────────────────
# Arsenal + Liverpool (linha alta / alta pressão) e Southampton + NForest (bloco baixo).
# Todos os 15 têm metadata.json + rosters.json + checkpoint v1 disponíveis.
SAMPLE_GAMES = [
    # Arsenal (4 jogos: 2 fora, 2 casa)
    32123,  # West Ham vs Arsenal
    32157,  # Crystal Palace vs Arsenal
    32205,  # Arsenal vs Aston Villa
    32257,  # Nottingham Forest vs Arsenal
    # Liverpool (4 jogos: 2 fora, 2 casa)
    32114,  # Southampton vs Liverpool
    32200,  # Nottingham Forest vs Liverpool
    32252,  # Manchester City vs Liverpool
    32294,  # Liverpool vs Everton
    # Southampton (4 jogos)
    32134,  # Southampton vs Chelsea
    32173,  # Southampton vs West Ham
    32293,  # Southampton vs Crystal Palace
    32361,  # Everton vs Southampton   ← jogo com tracking em data/raw (já validado)
    # Nottingham Forest (3 jogos)
    32121,  # Nottingham Forest vs Ipswich Town
    32172,  # Nottingham Forest vs Tottenham Hotspur
    32271,  # Nottingham Forest vs Manchester City
]
assert len(SAMPLE_GAMES) == 15

# Variantes de FUSÃO novas (a avaliar vs dei_pc_only) e todas as métricas
FUSION_VARIANTS = ["dei_cont", "dei_zone", "dei_supr", "dei_supr_g2", "dei_full_top"]
GATE_THRESHOLD  = 0.85
METRICS         = deiv2.METRICS
POS_GROUP       = deiv2.POS_GROUP
MIN_SOAS        = 30   # mínimo de SOAs por jogador para entrar na análise


# ── helpers ───────────────────────────────────────────────────────────────────
def sep(title="", w=72):
    if title:
        print(f"\n{'─'*4} {title} {'─'*(w - 6 - len(title))}")
    else:
        print("─" * w)


def spearman(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    return float(spearmanr(a[mask], b[mask]).statistic)


# ── ETAPA 1: rodar runner v2 nos 15 jogos ────────────────────────────────────
def run_sample(xt_grid, chains, actions):
    deiv2.OUTDIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for mid in SAMPLE_GAMES:
        out_path = deiv2.OUTDIR / f"{mid}.parquet"
        if out_path.exists():
            print(f"  {mid}: checkpoint existente — pulando execução", flush=True)
            all_rows.append(pd.read_parquet(out_path))
            continue
        print(f"  {mid}: computando ...", end=" ", flush=True)
        try:
            df, n_used, n_skip, n_dt_warn = deiv2.process_game(
                mid, xt_grid, chains, actions)
            deiv2.atomic_write(df, out_path)
            print(f"ok  ({len(df)} linhas, SOAs ok={n_used} skip={n_skip} dt_warn={n_dt_warn})",
                  flush=True)
            all_rows.append(df)
        except Exception as exc:
            print(f"FALHA: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


# ── ETAPA 2: agregar por jogador ─────────────────────────────────────────────
def aggregate(per_soa: pd.DataFrame) -> pd.DataFrame:
    g = per_soa.groupby("player_id")
    agg = g[METRICS + ["seconds"]].sum()
    agg["n_soas"]    = g.size()
    agg["name"]      = g["name"].first()
    agg["pos"]       = g["pos"].apply(lambda s: s.value_counts().index[0])
    agg["pos_group"] = agg["pos"].map(POS_GROUP).fillna("OTHER")
    agg["is_gk"]     = agg["pos"] == "GK"
    agg = agg[agg["n_soas"] >= MIN_SOAS].copy()
    for m in METRICS:
        agg[f"{m}_per_sec"] = agg[m] / agg["seconds"].replace(0, np.nan)
    return agg.reset_index()


# ── ETAPA 3: análise ─────────────────────────────────────────────────────────
def analyse(agg: pd.DataFrame, per_soa: pd.DataFrame) -> bool:
    all_pass = True

    # ── 3a. Spearman entre todas as variantes _per_sec ────────────────────────
    sep("Matriz Spearman — variantes _per_sec")
    per_sec_cols = [f"{m}_per_sec" for m in METRICS]
    vals = agg[per_sec_cols].values.T.astype(float)
    names = [c.replace("_per_sec", "") for c in per_sec_cols]
    w = 13
    header = f"{'':>{w}}" + "".join(f"{n:>{w}}" for n in names)
    print(header)
    for i, ni in enumerate(names):
        row = f"{ni:>{w}}"
        for j in range(len(names)):
            r = spearman(vals[i], vals[j])
            row += f"{r:>{w}.3f}" if np.isfinite(r) else f"{'NaN':>{w}}"
        print(row)

    # ── 3b. Número-gate: ρ(fusão, pc_only) ───────────────────────────────────
    sep("Gate — ρ(fusão nova, dei_pc_only_per_sec)")
    pc_only = agg["dei_pc_only_per_sec"].values.astype(float)
    gate_results = {}
    for fv in FUSION_VARIANTS:
        col = f"{fv}_per_sec"
        r = spearman(agg[col].values.astype(float), pc_only)
        gate_results[fv] = r
        status = "✓ PASS" if (np.isfinite(r) and r < GATE_THRESHOLD) else "✗ FAIL"
        print(f"  ρ({fv:>18s}, pc_only) = {r:+.4f}  {status}")
    gate_ok = any(np.isfinite(v) and v < GATE_THRESHOLD for v in gate_results.values())
    overall = "APROVADO" if gate_ok else "REPROVADO"
    print(f"\n  Critério: ≥1 fusão com ρ < {GATE_THRESHOLD}  →  {overall}")
    if not gate_ok:
        all_pass = False

    # ── 3c. Razão GK / CB (mediana) por variante ──────────────────────────────
    sep("Razão GK/CB (mediana) por variante _per_sec")
    gk_mask = agg["pos_group"] == "GK"
    cb_mask = agg["pos_group"] == "CB"
    n_gk, n_cb = int(gk_mask.sum()), int(cb_mask.sum())
    print(f"  Jogadores: GK={n_gk}  CB={n_cb}  (mín_soas={MIN_SOAS})")
    for m in METRICS:
        col = f"{m}_per_sec"
        med_gk = float(agg.loc[gk_mask, col].median()) if n_gk else np.nan
        med_cb = float(agg.loc[cb_mask, col].median()) if n_cb else np.nan
        ratio = med_gk / med_cb if (n_cb and abs(med_cb) > 1e-12) else np.nan
        print(f"  {m:<22s}  GK={med_gk:+.4f}  CB={med_cb:+.4f}  ratio={ratio:+.2f}")

    # ── 3d. Checagens de integridade ──────────────────────────────────────────
    sep("Checagens de integridade")

    # (i) Σseconds vs duração das SOAs
    ratio_s = per_soa["seconds"] / per_soa["duration"].replace(0, np.nan)
    in_range = ((ratio_s >= 0.5) & (ratio_s <= 2.0)).sum()
    frac_ok = in_range / len(per_soa)
    ok_str = "✓" if frac_ok >= 0.90 else "✗"
    print(f"  {ok_str} seconds/duration in [0.5,2.0]: {in_range}/{len(per_soa)} ({100*frac_ok:.1f}%)")
    print(f"     seconds/duration: med={ratio_s.median():.3f}  p5={ratio_s.quantile(.05):.3f}"
          f"  p95={ratio_s.quantile(.95):.3f}")
    if frac_ok < 0.90:
        all_pass = False

    # (ii) dei_cont == dei_credit − dei_debit
    residual = agg["dei_cont"] - (agg["dei_credit"] - agg["dei_debit"])
    max_res = float(residual.abs().max())
    ok_str = "✓" if max_res < 1e-6 else "✗"
    print(f"  {ok_str} dei_cont == credit−debit: max|residual| = {max_res:.2e}")
    if max_res >= 1e-6:
        all_pass = False

    # (iii) NaN / inf
    per_sec_vals = agg[[f"{m}_per_sec" for m in METRICS]]
    n_nan = int(per_sec_vals.isna().sum().sum())
    n_inf = int(np.isinf(per_sec_vals.values).sum())
    ok_str = "✓" if (n_nan + n_inf == 0) else "✗"
    print(f"  {ok_str} NaN={n_nan}  Inf={n_inf}  (nas variantes _per_sec)")
    if n_nan + n_inf > 0:
        print(f"     Colunas com NaN: {list(per_sec_vals.columns[per_sec_vals.isna().any()])}")
        all_pass = False

    # (iv) dei_full v1 vs v2
    sep("Sanidade dei_full v1 vs v2 (mesmos 15 jogos)")
    v1_parts = []
    for mid in SAMPLE_GAMES:
        fp = Path("results/dei_per_game") / f"{mid}.parquet"
        if fp.exists():
            v1_parts.append(pd.read_parquet(fp))
    if v1_parts:
        v1 = pd.concat(v1_parts, ignore_index=True)
        v1_agg = v1.groupby("player_id")["dei_full"].sum().reset_index()
        v2_agg = per_soa.groupby("player_id")["dei_full"].sum().reset_index()
        merged = v1_agg.merge(v2_agg, on="player_id", suffixes=("_v1", "_v2"))
        r_v1v2 = spearman(merged["dei_full_v1"].values, merged["dei_full_v2"].values)
        ok_str = "✓" if r_v1v2 >= 0.80 else "✗"
        print(f"  {ok_str} ρ(dei_full_v1, dei_full_v2) = {r_v1v2:.4f}"
              f"  (esperado alto ≥0.80, não igualdade)")
        print(f"     Jogadores em comum: {len(merged)}")
        if r_v1v2 < 0.80:
            all_pass = False
    else:
        print("  Nenhum checkpoint v1 encontrado — checagem pulada.")

    return all_pass


# ── ETAPA 4: veredito + instruções da rodada completa ─────────────────────────
def print_full_season_instructions():
    sep("INSTRUÇÕES: RODADA COMPLETA DA TEMPORADA (não execute automaticamente)")
    project = Path(".").resolve()
    print(f"""
  # Estimativa: ~6h com 6 shards em 32 cores (5 threads/shard).
  # Execute em tmux a partir do diretório do projeto ({project}):

  cd {project}
  for i in 0 1 2 3 4 5; do
    tmux new-window -n "deiv2_$i" \\
      "DEI_THREADS=5 venv/bin/python -u src/dei_runner_v2.py \\
       --shard $i --nshards 6 \\
       > results/log_deiv2_$i.log 2>&1; echo DONE_$i"
  done

  # Monitorar progresso:
  tail -f results/log_deiv2_0.log   # (ou log_deiv2_1, etc.)

  # Após todos os shards concluírem:
  venv/bin/python src/dei_runner_v2.py --merge --min-seconds 600
  # Saída: data/processed/dei_v2_season.parquet
""")


def main():
    print("=" * 72)
    print("PROTO_ABLATION — gate de protótipo DEI v2")
    print(f"N={len(SAMPLE_GAMES)} jogos | mín_soas={MIN_SOAS} | gate_ρ<{GATE_THRESHOLD}")
    print("=" * 72)

    # Carrega artefatos v2
    print("\nCarregando artefatos v2 ...")
    xt_grid = np.load(deiv2.XT_GRID_FILE)
    chains  = pd.read_parquet(deiv2.CHAINS_FILE)
    actions = pd.read_parquet(deiv2.ACTIONS_FILE)
    print(f"  xt_grid {xt_grid.shape} | chains {len(chains):,} "
          f"| actions {len(actions):,}")

    # Etapa 1: rodar runner v2
    sep("Etapa 1 — executando runner v2 nos 15 jogos")
    per_soa = run_sample(xt_grid, chains, actions)
    if per_soa.empty:
        print("ERRO: nenhum dado gerado.", file=sys.stderr)
        sys.exit(1)
    print(f"\n  Total: {len(per_soa):,} linhas per-SOA "
          f"| {per_soa['match_id'].nunique()} jogos "
          f"| {per_soa['chain_id'].nunique()} chains únicas")

    # Etapa 2: agregar por jogador
    sep("Etapa 2 — agregação por jogador (mín_soas={})".format(MIN_SOAS))
    agg = aggregate(per_soa)
    print(f"  Jogadores com ≥{MIN_SOAS} SOAs: {len(agg)}")
    print("  Por grupo posicional:")
    print(agg["pos_group"].value_counts().to_string(name=False))

    if len(agg) < 5:
        print("ERRO: jogadores insuficientes para análise estatística.", file=sys.stderr)
        sys.exit(1)

    # Etapa 3: análise
    sep("Etapa 3 — análise")
    gate_pass = analyse(agg, per_soa)

    # Veredito
    sep("VEREDITO FINAL")
    if gate_pass:
        print("  ✓ GATE APROVADO — ≥1 métrica de fusão desacopla do PC puro.")
        print("    Rodada completa da temporada está liberada.")
    else:
        print("  ✗ GATE REPROVADO — nenhuma métrica de fusão desacouplou do PC puro.")
        print("    Revisar fórmulas antes da rodada completa.")

    # Instruções da rodada completa (nunca executadas aqui)
    print_full_season_instructions()

    print("=" * 72)
    print("proto_ablation.py concluído.")
    print("=" * 72)


if __name__ == "__main__":
    main()

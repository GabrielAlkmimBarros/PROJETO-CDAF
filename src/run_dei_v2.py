#!/usr/bin/env python3
"""run_dei_v2.py — driver robusto do dei_runner_v2.

Roda UM jogo por vez em subprocesso, com timeout de parede. Se o jogo travar
(inclusive em código C do pitch control, que o SIGALRM interno NÃO alcança),
o subprocesso é morto via SIGKILL e o driver segue para o próximo.

Por que subprocesso: o hang observado (ex.: jogo 32028) ocorre dentro da
computação de pitch control em C/torch; nesse estado o interpretador Python
nunca retoma o controle, então signal.alarm() jamais dispara. Só matar o
processo de fora resolve.

Cada subprocesso recarrega os artefatos (xt_grid/chains/actions, ~2-4s) — custo
aceitável pela robustez. Jogos já processados são pulados pelo próprio runner.

Uso (da raiz do projeto):
    python src/run_dei_v2.py --timeout 900
    python src/run_dei_v2.py --timeout 900 --threads 8
    python src/run_dei_v2.py --timeout 900 --games 32028,32029
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RUNNER        = "src/dei_runner_v2.py"
OUTDIR        = Path("results/dei_per_soa")
TRACKING_ROOT = Path("data/dados_drive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=900,
                    help="timeout de parede por jogo em segundos (padrão 900 = 15 min)")
    ap.add_argument("--games", type=str, default="",
                    help="lista de match_ids (vírgula); padrão = todos os faltantes")
    ap.add_argument("--threads", type=int, default=0,
                    help="valor de DEI_THREADS para cada subprocesso (0 = não setar)")
    args = ap.parse_args()

    if args.games:
        games = [int(x) for x in args.games.split(",") if x.strip()]
    else:
        local = sorted(int(d.name) for d in TRACKING_ROOT.iterdir()
                       if d.is_dir() and d.name.isdigit())
        games = [g for g in local if not (OUTDIR / f"{g}.parquet").exists()]

    print(f"Jogos a processar: {len(games)} | timeout={args.timeout}s "
          f"({args.timeout/60:.0f} min)", flush=True)

    env = dict(os.environ)
    if args.threads:
        env["DEI_THREADS"] = str(args.threads)

    feitos, timeouts, falhas = [], [], []
    t_inicio = time.time()

    for i, mid in enumerate(games, 1):
        print(f"\n[{i}/{len(games)}] jogo {mid} ...", flush=True)
        t0 = time.time()
        try:
            r = subprocess.run(
                [sys.executable, "-u", RUNNER, "--games", str(mid)],
                timeout=args.timeout, env=env,
            )
            dt = time.time() - t0
            if (OUTDIR / f"{mid}.parquet").exists():
                print(f"  OK ({dt:.0f}s)", flush=True)
                feitos.append(mid)
            else:
                print(f"  FALHA (rc={r.returncode}, {dt:.0f}s, sem arquivo)", flush=True)
                falhas.append(mid)
        except subprocess.TimeoutExpired:
            # subprocess.run mata o filho (SIGKILL) antes de re-levantar a exceção
            print(f"  TIMEOUT (> {args.timeout}s) — processo morto e jogo pulado", flush=True)
            timeouts.append(mid)

    total = time.time() - t_inicio
    print("\n" + "=" * 60)
    print(f"RESUMO  ({total/60:.1f} min)")
    print(f"  OK:      {len(feitos)}")
    print(f"  TIMEOUT: {len(timeouts)}  {timeouts if timeouts else ''}")
    print(f"  FALHA:   {len(falhas)}  {falhas if falhas else ''}")
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()

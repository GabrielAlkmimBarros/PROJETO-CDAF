#!/usr/bin/env python3
"""top_contribs.py — Maiores contribuições defensivas de UM jogador na temporada.

Varre todos os results/dei_per_soa/*.parquet, filtra um jogador, ranqueia as SOAs
dele por uma métrica e plota um gráfico de barras das maiores contribuições.
Cada barra é uma SOA (sequência ofensiva ameaçadora) que o jogador defendeu;
a anotação traz adversário, período e duração, e ao final o script imprime os
comandos prontos do render_soa.py para visualizar as top SOAs no "campinho".

Métrica padrão: dei_credit (ameaça efetivamente suprimida na sequência, ≥0).
Use --metric dei_cont para o fluxo líquido, ou dei_supr_g2 / dei_zone p/ ocupação.

Uso (da raiz do projeto):
  python src/top_contribs.py --player "Huijsen"
  python src/top_contribs.py --player "Gueye" --metric dei_cont --top 15
  python src/top_contribs.py --player "Murillo" --metric dei_credit --only-shots
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PER_SOA_DIR = Path("results/dei_per_soa")
META_DIR    = Path("data/dados_drive")
OUTDIR      = Path("results/figures_v2")

# métricas que o render_soa.py sabe animar (para sugerir o comando certo)
RENDER_METRICS = {"dei_cont", "dei_supr_g2", "dei_zone"}

METRIC_DESC = {
    "dei_credit":  "ameaça suprimida (crédito defensivo, ≥0)",
    "dei_cont":    "fluxo líquido de contenção (crédito − débito)",
    "dei_supr_g2": "contrafactual de supressão (xt²)",
    "dei_zone":    "controle da zona de ameaça",
    "dei_disc_v2": "cobertura no momento do evento",
}


def build_team_name_map():
    """id (str) -> nome da equipe, a partir dos metadata.json."""
    id2name = {}
    for p in META_DIR.iterdir():
        mf = p / "metadata.json"
        if not mf.exists():
            continue
        meta = json.load(open(mf))
        for side in ("homeTeam", "awayTeam"):
            t = meta[side]
            id2name[int(t["id"])] = t["name"]
    return id2name


def load_player_soas(player: str) -> pd.DataFrame:
    cols = ["match_id", "chain_id", "name", "pos", "def_team", "atk_team_id",
            "period", "seconds", "duration", "delta_xt_sum",
            "ended_in_shot", "ended_in_goal",
            "dei_cont", "dei_credit", "dei_debit", "dei_zone",
            "dei_supr_g2", "dei_disc_v2"]
    parts = []
    for f in sorted(PER_SOA_DIR.glob("*.parquet")):
        df = pd.read_parquet(f, columns=cols)
        hit = df[df["name"].str.contains(player, case=False, na=False)]
        if len(hit):
            parts.append(hit)
    if not parts:
        raise SystemExit(f"Nenhuma SOA encontrada para jogador ~ '{player}'.")
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--player", required=True, help="nome (ou trecho) do jogador")
    ap.add_argument("--metric", default="dei_credit",
                    choices=list(METRIC_DESC.keys()),
                    help="métrica para ranquear as SOAs (padrão dei_credit)")
    ap.add_argument("--top", type=int, default=12, help="quantas SOAs mostrar")
    ap.add_argument("--only-shots", action="store_true",
                    help="só SOAs que terminaram em finalização")
    ap.add_argument("--clean", action="store_true",
                    help="só SOAs SEM chute e SEM gol (ameaça neutralizada) — "
                         "as únicas em que a cobertura comprovadamente funcionou")
    ap.add_argument("--raw", action="store_true",
                    help="desliga a correção de desfecho (mantém crédito em SOAs de gol)")
    args = ap.parse_args()

    id2name = build_team_name_map()
    soas = load_player_soas(args.player)

    # nome canônico (mais frequente entre os matches do trecho buscado)
    pname = soas["name"].value_counts().index[0]
    soas = soas[soas["name"] == pname].copy()
    team = soas["def_team"].value_counts().index[0]
    soas["adversario"] = soas["atk_team_id"].map(id2name).fillna("?")

    if args.only_shots and args.clean:
        raise SystemExit("--only-shots e --clean são mutuamente exclusivos.")
    if args.only_shots:
        soas = soas[soas["ended_in_shot"]].copy()
        if soas.empty:
            raise SystemExit("Nenhuma SOA com finalização para esse filtro.")
    if args.clean:
        soas = soas[(~soas["ended_in_shot"]) & (~soas["ended_in_goal"])].copy()
        if soas.empty:
            raise SystemExit("Nenhuma SOA limpa (sem chute/gol) para esse jogador.")

    # ── correção de desfecho ──────────────────────────────────────────────────
    # dei_disc/credit creditam PRESENÇA, não sucesso no duelo. Uma SOA que vira gol
    # da zona coberta é uma FALHA, não contribuição (caso Semedo). Por padrão a
    # ordenação penaliza (inverte o sinal) SOAs que terminam em gol, para que
    # falhas nunca sejam selecionadas como "maior contribuição".
    m = args.metric
    soas["contrib_val"] = soas[m].astype(float)
    if not args.raw and not args.clean:
        gmask = soas["ended_in_goal"]
        soas.loc[gmask, "contrib_val"] = -soas.loc[gmask, m].astype(float)

    top = soas.nlargest(args.top, "contrib_val").reset_index(drop=True)

    # rótulo de desfecho por SOA
    def _outcome(r):
        if r.ended_in_goal: return "GOL"
        if r.ended_in_shot: return "shot"
        return "limpa"
    corr = "OFF (--raw)" if args.raw else ("n/a (--clean)" if args.clean else "ON: gol→penalidade")

    # ── resumo no terminal ────────────────────────────────────────────────────
    filtro = " · só limpas (sem chute/gol)" if args.clean else (" · só finalizações" if args.only_shots else "")
    print(f"\n{pname} ({team}) — {len(soas)} SOAs{filtro}")
    print(f"Métrica: {m}  [{METRIC_DESC[m]}]  | correção de desfecho: {corr}")
    print(f"  soma(corrigida)={soas['contrib_val'].sum():+.4f}  máx={soas['contrib_val'].max():+.5f}\n")
    print(f"Top {len(top)} SOAs por contribuição corrigida:")
    show = top.copy()
    show["desfecho"] = [_outcome(r) for r in show.itertuples()]
    show["contrib"] = show["contrib_val"]
    print(show[["match_id", "chain_id", "adversario", "period",
                "seconds", "contrib", "desfecho"]].to_string(
        formatters={"contrib": "{:+.5f}".format, "seconds": "{:.1f}".format}))

    # ── gráfico ───────────────────────────────────────────────────────────────
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(top) + 2))
    order = top.iloc[::-1].reset_index(drop=True)          # maior no topo
    cmap = {"GOL": "#c0392b", "shot": "#e67e22", "limpa": "#1a7a4a"}
    colors = [cmap[_outcome(r)] for r in order.itertuples()]
    bars = ax.barh(range(len(order)), order["contrib_val"], color=colors,
                   edgecolor="white", linewidth=0.6, alpha=0.9)

    labels = [f"vs {r.adversario} · P{int(r.period)} · {r.seconds:.0f}s "
              f"(ch {int(r.chain_id)})" for r in order.itertuples()]
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=8.5)

    xmax = float(np.abs(order["contrib_val"]).max())
    for bar, r in zip(bars, order.itertuples()):
        oc = _outcome(r)
        tag = f"{r.contrib_val:+.4f}" + ("" if oc == "limpa" else f"  ({oc})")
        off = xmax * 0.01 if r.contrib_val >= 0 else -xmax * 0.01
        ha = "left" if r.contrib_val >= 0 else "right"
        ax.text(r.contrib_val + off, bar.get_y() + bar.get_height() / 2,
                tag, va="center", ha=ha, fontsize=8)

    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel(f"{m} (contribuição corrigida pelo desfecho)  —  {METRIC_DESC[m]}", fontsize=10)
    ax.set_title(
        f"Contribuições defensivas — {pname} ({team})\n"
        f"PL 2024-25 · top {len(top)} SOAs por {m}{filtro}",
        fontsize=11, fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.set_xlim(-xmax * 1.18, xmax * 1.18)
    # legenda de cor
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#1a7a4a", label="ameaça neutralizada (limpa)"),
                       Patch(color="#e67e22", label="terminou em chute"),
                       Patch(color="#c0392b", label="terminou em gol (penalidade)")],
              fontsize=8, loc="lower right")

    plt.tight_layout()
    safe = pname.lower().replace(" ", "_")
    out = OUTDIR / f"top_contribs_{safe}_{m}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nGráfico salvo: {out}")

    # ── comandos de render para as 3 maiores ──────────────────────────────────
    rmetric = m if m in RENDER_METRICS else "dei_cont"
    print(f"\nPara visualizar as top SOAs no campinho (render_soa.py):")
    for r in top.head(3).itertuples():
        print(f"  python src/render_soa.py --match {int(r.match_id)} "
              f"--chain {int(r.chain_id)} --player \"{pname}\" --metric {rmetric}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""DEI runner — versão batch do dei.ipynb para rodar a TEMPORADA inteira no tmux.

NÃO substitui o notebook; é uma versão alternativa para escala (259 jogos / ~9k SOAs).

Características pensadas para rodas longas (~horas):
  • CHECKPOINT por jogo  : grava results/dei_per_game/{match_id}.parquet ao terminar
                           cada jogo (escrita atômica). Crash/desconexão nunca custa
                           mais que 1 jogo.
  • RESUME automático    : ao iniciar, pula jogos cujo parquet já existe.
  • SHARDING             : --shard i --nshards N processa só a fatia i (i em 0..N-1).
                           Rode N processos em tmux (32 cores ⇒ ~6 processos) para
                           cair de ~30h para ~5-6h. O design "1 parquet por jogo"
                           torna o sharding trivial e sem conflito.
  • LOG + tqdm + try/except por jogo, tudo com flush.

Métricas calculadas (uma passada, maior=melhor; sinal e orientação já corrigidos):
  • dei_full     : Σ_t Σ_xy xT·PC_def_j                  (ocupação de espaço valioso, H1)
  • dei_supr     : Σ_t Σ_xy xT·PC_atk·PC_def_j/(1−PC_def_j)  (supressão marginal /
                   contrafactual analítico — validado r=0.96 vs recomputar PPCF)
  • dei_pc_only  : Σ_t Σ_xy PC_def_j                     (ablação: controle sem valor)
  • dei_xt_only  : Σ_t ameaça_total / n_def              (ablação: valor sem posição)
  • dei_disc     : Σ_eventos xT(e)·PC_def_j_médio        (ameaça coberta, discreto)

Guarda SOMA por jogador×jogo + denominadores (n_soas, n_involved, exposure). As
normalizações são derivadas no --merge:
  (b) _per_soa       = dei / n_soas                  (sempre disponível)
  (c) _per_involved  = dei / n_involved              (exige re-rodar: vem do PC)
  (d) _per_exposure  = dei / Σ_t|Δthreat|·ctrl_j     (exige re-rodar: vem do PC)
  (d-proxy) _per_threat = dei / dei_xt_only          (≈ proporcional ao perigo recebido;
                          derivável de checkpoints ANTIGOS, sem re-rodar)
player_id (id real do roster) permite agregar por jogador na temporada (player_uid
"team:shirt" repete entre jogos).

Uso:
    # 1 processo (lento, ~30h):
    python dei_runner.py
    # 6 processos em paralelo (tmux), ~5-6h:
    for i in 0 1 2 3 4 5; do
        tmux new -d -s dei$i "cd .../PROJETO-CDAF && \
          venv/bin/python -u src/dei_runner.py --shard $i --nshards 6 \
          > results/log_dei_$i.log 2>&1"
    done
    # ao final, juntar tudo:
    python dei_runner.py --merge
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import zoom

import gandula
from gandula.schemas.pitch import GandulaPitchCoordinateCenter, PredefinedGandulaPitchSize
from gandula.utils.gandula_enhancer import change_pitch_standards
from gandula.utils.pitch_control import PitchControlConfig, PitchControlService

# ── Config ───────────────────────────────────────────────────────────────────
L, W = 105.0, 68.0
PROC = Path("data/processed")
TRACKING_ROOT = Path("data/dados_drive")          # universo: 259 jogos baixados
OUTDIR = Path("results/dei_per_game")
GAUSS, GRID = 50, (105, 68)
MIN_FRAMES, STEP, DELTA = 75, 5, 0.6
INVOLVE_MIN = 0.05   # (c) controle médio mínimo na zona de ameaça p/ a SOA contar como "envolvida" — CALIBRAR
# Trava de memória: SOAs MUITO longas (raras, ex. 90s) geram tensores de dezenas
# de GB no pitch control. Acima deste nº de frames (após downsample p/ 5fps),
# reamostra uniformemente para limitar o pico de RAM. 200 frames ≈ 40s de jogo,
# então só outliers extremos são afetados (impacto desprezível no DEI somado).
MAX_DS_FRAMES = 200

_PC = None  # PitchControlService lazy (cada processo cria o seu)


def pc_service():
    global _PC
    if _PC is None:
        _PC = PitchControlService(PitchControlConfig(
            grid_x=GRID[0], grid_y=GRID[1], gauss_points=GAUSS, torch_device="cpu"))
    return _PC


# ── IO / orientação (idênticos ao notebook, já validados) ────────────────────
def load_tracking(mid):
    md = TRACKING_ROOT / str(mid)
    frames = gandula.get_frames(str(md), mid)
    meta_df, pb = gandula.pff_frames_to_dataframe(frames)
    _, pb = change_pitch_standards((meta_df, pb), PredefinedGandulaPitchSize(type="meters"),
                                   GandulaPitchCoordinateCenter.BOTTOM_LEFT_CORNER)
    pb = pb.copy()
    pb["player_uid"] = pb["team"].astype(str) + ":" + pb["shirt"].astype(str)
    pb = pb[["frame_id", "period", "elapsed_seconds", "team",
             "player_uid", "x", "y", "ball_x", "ball_y"]]
    meta = json.loads((md / "metadata.json").read_text())
    return pb, meta


def rosters(mid):
    return json.load(open(TRACKING_ROOT / str(mid) / "rosters.json"))


def attack_side(team_id, meta):
    return "home" if int(team_id) == int(meta["homeTeam"]["id"]) else "away"


def build_dirs(trk, mid, meta):
    hid = int(meta["homeTeam"]["id"])
    gk = {"home": set(), "away": set()}
    for r in rosters(mid):
        if r.get("positionGroupType") == "GK":
            gk["home" if int(r["team"]["id"]) == hid else "away"].add(str(r["shirtNumber"]))
    dirs = {}
    for period in (1, 2):
        sub = trk[trk["period"] == period]
        sh = sub["player_uid"].str.split(":").str[1]
        for side in ("home", "away"):
            gkx = sub.loc[(sub["team"] == side) & sh.isin(gk[side]), "x"].mean()
            dirs[(period, side)] = -1 if gkx > L / 2 else +1
    return dirs


def canon(win, d):
    if d > 0:
        return win
    w = win.copy()
    w["x"] = L - w["x"]; w["y"] = W - w["y"]
    w["ball_x"] = L - w["ball_x"]; w["ball_y"] = W - w["ball_y"]
    return w


def xt_on_grid(xt_grid, gx, gy):
    return zoom(xt_grid, (gy / xt_grid.shape[0], gx / xt_grid.shape[1]), order=1).T  # [X,Y]


# ── roster: mapa shirt→(player_id real, nome, posição) por lado ──────────────
def roster_maps(mid, meta):
    hid = int(meta["homeTeam"]["id"])
    m = {"home": {}, "away": {}}
    for r in rosters(mid):
        side = "home" if int(r["team"]["id"]) == hid else "away"
        m[side][str(r["shirtNumber"])] = (str(r["player"]["id"]),
                                          r["player"].get("nickname", "?"),
                                          r.get("positionGroupType", "?"))
    return m


# ── processa 1 jogo → DataFrame por jogador (somas + n_soas) ─────────────────
def process_game(mid, xt_grid, chains, actions):
    from collections import defaultdict
    pc = pc_service()
    trk, meta = load_tracking(mid)
    dirs = build_dirs(trk, mid, meta)
    rmap = roster_maps(mid, meta)
    off = {1: float(meta["startPeriod1"]), 2: float(meta["startPeriod2"])}
    soas = chains[(chains["match_id"] == mid) & chains["is_soa"]]

    acc = defaultdict(lambda: defaultdict(float))
    n_soas_def = defaultdict(int)
    n_involved = defaultdict(int)      # (c) SOAs em que controlou a zona de ameaça
    expo_acc   = defaultdict(float)    # (d) Σ_t |Δthreat|·ctrl_j
    n_used = n_skip = 0

    for _, soa in soas.iterrows():
        period = int(soa["period"])
        s, e = soa["start_time"] - off[period], soa["end_time"] - off[period]
        m = (trk["period"] == period) & (trk["elapsed_seconds"] >= s) & (trk["elapsed_seconds"] <= e)
        win = trk.loc[m]
        if win["frame_id"].nunique() < MIN_FRAMES:
            n_skip += 1
            continue
        ufr = sorted(win["frame_id"].unique())
        keep = ufr[::STEP]
        if len(keep) > MAX_DS_FRAMES:                      # trava de RAM p/ SOAs gigantes
            idx = np.linspace(0, len(keep) - 1, MAX_DS_FRAMES).round().astype(int)
            keep = [keep[i] for i in sorted(set(idx))]
        win_ds = win[win["frame_id"].isin(keep)].copy()
        att = attack_side(soa["team_id"], meta)
        win_ds = canon(win_ds, dirs[(period, att)])
        try:
            res = pc.compute_window(win_ds, attacking_team=att)
        except Exception:
            n_skip += 1
            continue

        ppc = res.player_control
        if hasattr(ppc, "detach"):
            ppc = ppc.detach().cpu().numpy()
        na = len(res.attacking_player_ids)
        a_pc, d_pc = ppc[:na], ppc[na:]
        d_ids = res.defending_player_ids
        n_d = len(d_ids)
        gx, gy = res.team_control_numpy().shape[1:]
        xt_g = xt_on_grid(xt_grid, gx, gy)

        S_a = a_pc.sum(0)                                       # PC_atk [T,X,Y]
        thr = (xt_g[None] * S_a).sum(axis=(1, 2))              # ameaça total [T]
        gain = S_a[None] * d_pc / np.clip(1.0 - d_pc, 1e-6, None)   # ΔPC_atk aprox

        dei_full    = (xt_g[None, None] * d_pc).sum(axis=(1, 2, 3))
        dei_supr    = (xt_g[None, None] * gain).sum(axis=(1, 2, 3))
        dei_pc_only = d_pc.sum(axis=(1, 2, 3))
        dei_xt_only = np.full(n_d, thr.sum() / n_d)

        # ── denominadores p/ normalizações (c) e (d) ─────────────────────────
        pcxt    = xt_g[None] * S_a                              # [T,X,Y]  (thr não-somado)
        wsurf   = pcxt / (pcxt.sum(axis=(1, 2), keepdims=True) + 1e-9)
        ctrl_t  = (d_pc * wsurf[None]).sum(axis=(2, 3))         # [P_def,T] controle da zona de ameaça
        dthr    = np.diff(thr, prepend=thr[0])                 # [T]
        involve = ctrl_t.mean(axis=1)                          # [P_def] (c) controle médio
        expo    = np.sum(np.abs(dthr)[None] * ctrl_t, axis=1)  # [P_def] (d) ameaça que passou pela zona

        for j, pid in enumerate(d_ids):
            a = acc[pid]
            a["dei_full"] += float(dei_full[j])
            a["dei_supr"] += float(dei_supr[j])
            a["dei_pc_only"] += float(dei_pc_only[j])
            a["dei_xt_only"] += float(dei_xt_only[j])
            n_soas_def[pid] += 1                       # (b)
            expo_acc[pid]   += float(expo[j])          # (d)
            if involve[j] >= INVOLVE_MIN:              # (c)
                n_involved[pid] += 1

        # discreto (ameaça coberta)
        f2s = win_ds.drop_duplicates("frame_id").set_index("frame_id")["elapsed_seconds"].to_dict()
        tsec = np.array([f2s[f] for f in res.frame_ids])
        ev = actions[(actions["match_id"] == mid) & (actions["period"] == period) &
                     (actions["team_id"] == soa["team_id"]) &
                     (actions["start_time"] >= soa["start_time"]) &
                     (actions["start_time"] <= soa["end_time"])]
        for _, e_ in ev.iterrows():
            xi = int(np.clip(e_["x"] / L * gx, 0, gx - 1))
            yi = int(np.clip(e_["y"] / W * gy, 0, gy - 1))
            inw = np.abs(tsec - (e_["start_time"] - off[period])) <= DELTA
            if not inw.any():
                continue
            xt_e = float(xt_g[xi, yi])
            for j, pid in enumerate(d_ids):
                acc[pid]["dei_disc"] += xt_e * float(d_pc[j, inw, xi, yi].mean())

        n_used += 1

    # monta DataFrame por jogador
    rows = []
    for pid, mets in acc.items():
        side, shirt = pid.split(":")
        real_id, name, pos = rmap[side].get(shirt, ("?", "?", "?"))
        team = meta["homeTeam"]["name"] if side == "home" else meta["awayTeam"]["name"]
        rows.append({
            "match_id": mid, "player_uid": pid, "player_id": real_id,
            "name": name, "pos": pos, "team": team,
            "n_soas": n_soas_def[pid],
            "n_involved": n_involved[pid], "exposure": expo_acc[pid],
            "dei_full": mets["dei_full"], "dei_supr": mets["dei_supr"],
            "dei_pc_only": mets["dei_pc_only"], "dei_xt_only": mets["dei_xt_only"],
            "dei_disc": mets["dei_disc"],
        })
    del trk
    gc.collect()
    return pd.DataFrame(rows), n_used, n_skip


def atomic_write(df, path):
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


# ── merge: junta os per-game e gera season por jogador ───────────────────────
def do_merge():
    files = sorted(OUTDIR.glob("*.parquet"))
    if not files:
        print("Nenhum parquet por jogo em", OUTDIR); return
    full = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    full.to_parquet(PROC / "dei_results_full.parquet", index=False)
    print(f"Salvo data/processed/dei_results_full.parquet  ({len(full)} linhas jogador×jogo, "
          f"{full['match_id'].nunique()} jogos)")

    METRICS = ["dei_full", "dei_supr", "dei_pc_only", "dei_xt_only", "dei_disc"]
    MAIN    = ["dei_full", "dei_supr"]   # alvos das normalizações (c)/(d)
    # n_involved/exposure só existem em checkpoints da versão nova; agrega só os
    # que estiverem presentes (robusto a parquets antigos, sem quebrar o merge).
    extra = [c for c in ["n_involved", "exposure"] if c in full.columns]

    # agregação por JOGADOR na temporada (soma das métricas e dos denominadores)
    g = full.groupby("player_id")
    season = g[METRICS + ["n_soas"] + extra].sum()
    meta = g.agg(name=("name", "first"), pos=("pos", "last"),
                 jogos=("match_id", "nunique"))
    season = meta.join(season)

    # (b) ÷ SOAs enfrentadas — sempre disponível
    for m in METRICS:
        season[f"{m}_per_soa"] = season[m] / season["n_soas"].replace(0, np.nan)

    # (d-proxy) ÷ ameaça enfrentada — dei_xt_only ≈ Σ ameaça / n_def, logo FUNCIONA
    # nos checkpoints atuais SEM re-rodar. É a normalização "proporcional ao perigo
    # recebido" pedida (quanto suprime vs. quanto perigo o time enfrenta).
    threat_faced = season["dei_xt_only"].replace(0, np.nan)
    for m in MAIN:
        season[f"{m}_per_threat"] = season[m] / threat_faced

    # (c) ÷ SOAs em que se envolveu — exige re-rodar (n_involved vem do PC)
    if "n_involved" in season.columns:
        for m in MAIN:
            season[f"{m}_per_involved"] = season[m] / season["n_involved"].replace(0, np.nan)
    # (d) ÷ exposição Σ_t|Δthreat|·ctrl_j — exige re-rodar (exposure vem do PC)
    if "exposure" in season.columns:
        for m in MAIN:
            season[f"{m}_per_exposure"] = season[m] / season["exposure"].replace(0, np.nan)

    if not extra:
        print("⚠️ (c)/(d) puladas: checkpoints sem n_involved/exposure. "
              "Para popular: limpe results/dei_per_game/ e rode de novo. "
              "Disponíveis sem re-rodar: (b) _per_soa e (d-proxy) _per_threat.")

    season = season.reset_index()
    season.to_parquet(PROC / "dei_season_by_player.parquet", index=False)
    print(f"Salvo data/processed/dei_season_by_player.parquet  ({len(season)} jogadores)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0, help="índice da fatia (0..nshards-1)")
    ap.add_argument("--nshards", type=int, default=1, help="número de fatias/processos")
    ap.add_argument("--merge", action="store_true", help="só junta os per-game e sai")
    args = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    if args.merge:
        do_merge(); return

    # Limita threads do torch para não oversubscrever os núcleos (a causa do
    # travamento ao rodar vários processos). Defina DEI_THREADS no ambiente.
    nthr = os.environ.get("DEI_THREADS")
    if nthr:
        try:
            import torch
            torch.set_num_threads(int(nthr))
            print(f"[shard {args.shard}] torch threads limitado a {nthr}", flush=True)
        except Exception as exc:
            print(f"[shard {args.shard}] aviso: não limitou threads ({exc})", flush=True)

    xt_grid = np.load(PROC / "xt_grid.npy")
    chains = pd.read_parquet(PROC / "chains_OUT.parquet")
    actions = pd.read_parquet(PROC / "actions.parquet")

    all_games = sorted(int(d.name) for d in TRACKING_ROOT.iterdir()
                       if d.is_dir() and d.name.isdigit())
    mine = [g for i, g in enumerate(all_games) if i % args.nshards == args.shard]
    todo = [g for g in mine if not (OUTDIR / f"{g}.parquet").exists()]
    print(f"[shard {args.shard}/{args.nshards}] jogos meus={len(mine)} "
          f"já feitos={len(mine)-len(todo)} a fazer={len(todo)}", flush=True)

    try:
        from tqdm.auto import tqdm
        it = tqdm(todo, desc=f"shard{args.shard}", unit="jogo",
                  disable=not sys.stderr.isatty())   # sem lixo ANSI no log
    except Exception:
        it = todo

    for k, mid in enumerate(it):
        try:
            df, n_used, n_skip = process_game(mid, xt_grid, chains, actions)
            atomic_write(df, OUTDIR / f"{mid}.parquet")
            print(f"  [{args.shard}] jogo {mid}: {len(df)} jogadores, "
                  f"SOAs ok={n_used} skip={n_skip}", flush=True)
        except Exception as exc:
            print(f"  [{args.shard}] FALHA jogo {mid}: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
        gc.collect()

    print(f"[shard {args.shard}] concluído.", flush=True)


if __name__ == "__main__":
    main()
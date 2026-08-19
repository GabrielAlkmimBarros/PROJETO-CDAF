#!/usr/bin/env python3
"""DEI runner v2 — granularidade por SOA, tempo real (dt) e família de métricas de fluxo.

Reescrita do dei_runner.py (v1) preservando toda a infraestrutura de escala
(checkpoint atômico por jogo, resume, sharding, limite de threads do torch,
trava MAX_DS_FRAMES, canonicalização de orientação) e mudando o que a auditoria
do v1 expôs: estoque→fluxo, ausência de dt, colapso da fusão no PC puro,
granularidade insuficiente para validação.

NUNCA sobrescreve artefatos v1. Lê:
    data/processed/xt_grid_16x12.npy        (grid 16×12, build_xt_v2.py)
    data/processed/chains_OUT_v2.parquet    (end_time corrigido + soa_weight)
    data/processed/actions_v2.parquet       (delta_xt + end_time + x_end/y_end)
Grava:
    results/dei_per_soa/{match_id}.parquet   (1 linha por (match,chain,defensor))
    data/processed/dei_v2_season.parquet     (--merge)

────────────────────────────────────────────────────────────────────────────
GRANULARIDADE (2.1)
  Uma linha por (match_id, chain_id, player_uid). Mantém metadados da SOA para
  permitir, sem re-rodar: normalizações por SOA, confiabilidade split-half e
  validação por desfecho (ended_in_shot/goal, thr_end/thr_peak).

TEMPO REAL — dt (2.2)
  Os frames mantidos têm t_secs (period-clock). dt_t = np.diff(t_secs) com o
  último intervalo repetido na borda. TODA soma temporal é Σ valor·dt (antes era
  Σ valor com peso uniforme — penalizava inconsistentemente SOAs longas via o
  resample de MAX_DS_FRAMES).

MÉTRICAS (2.3) — todas MAIOR=MELHOR; xt_g = grid 16×12 reescalado p/ [X,Y].
  Notação por frame t, célula (x,y), defensor j:
    d_pc[j,t,x,y]  controle individual do defensor j         (gandula)
    S_a[t,x,y]     Σ controle do ATAQUE = a_pc.sum(0)
    xt_g[x,y]      valor xT canônico reescalado
    thr[t]         = Σ_xy xt_g·S_a                            (ameaça total no frame)
    dthr[t]        = diff(thr)                                (variação de ameaça)
    pcxt[t,x,y]    = xt_g·S_a                                 (ameaça não-somada)
    wsurf[t,x,y]   = pcxt / Σ_xy pcxt                         (peso da zona de ameaça)
    ctrl_t[j,t]    = Σ_xy d_pc·wsurf                          (controle da zona de ameaça)

  dei_cont   = Σ_t (−dthr)·ctrl_j·dt      ← FLUXO: suprimir ameaça credita; deixar crescer debita
     dei_credit = Σ_{dthr<0} (−dthr)·ctrl_j·dt   (≥0)
     dei_debit  = Σ_{dthr>0}   dthr ·ctrl_j·dt   (≥0)   ⇒  dei_cont = dei_credit − dei_debit
  dei_zone   = Σ_t thr·ctrl_j·dt          ← fusão LOCALIZADA (controle da zona × nível de ameaça)
  dei_supr   = Σ_t Σ_xy xt_g · S_a · min(d_pc/(1−d_pc), CAP) · dt   (contrafactual capado)
     dei_supr_g2 idem com xt_pow = xt_g**2 (acentua zonas de alto valor)
  dei_full   = Σ_t Σ_xy xt_g · d_pc · dt  (ocupação de espaço valioso, H1)
     dei_full_top idem restrito à máscara fixa xt_g ≥ p75
  dei_pc_only= Σ_t Σ_xy d_pc · dt         (ablação: controle SEM valor)
  dei_xt_only= Σ_t thr·dt / n_def         (ablação: valor SEM posição; igual p/ todos)
  dei_disc_v2= Σ_eventos delta_xt(e) · cobertura_j   (cobertura = média de d_pc na
               vizinhança 3×3 da célula de DESTINO, na janela ±0.6s em torno do
               end_time do evento). n_ev_matched/n_ev_skipped contam o casamento.

MERGE v2 (2.4)  → data/processed/dei_v2_season.parquet
  Soma por jogador-temporada + seconds + n_soas + threat_faced(Σ dei_xt_only).
  pos = moda PONDERADA por n_soas entre jogos (multi_pos se a moda <60% das SOAs).
  Normalizações _per_sec / _per_soa / _per_threat; flag is_gk; z-score DENTRO do
  grupo posicional (RCB/LCB/MCB→CB; RB/LB/RWB/LWB→FB; LW/RW/LM/RM→W; DM/CM/AM/CF/GK
  próprios; GK fora dos z-scores de linha). --min-seconds filtra exposição.

Uso:
    # 6 processos em paralelo (tmux), checkpoint por jogo:
    for i in 0 1 2 3 4 5; do
      tmux new -d -s deiv2_$i "cd .../PROJETO-CDAF && \
        DEI_THREADS=5 venv/bin/python -u src/dei_runner_v2.py --shard $i --nshards 6 \
        > results/log_deiv2_$i.log 2>&1"
    done
    # juntar a temporada:
    venv/bin/python src/dei_runner_v2.py --merge --min-seconds 600
"""
import argparse
import gc
import json
import os
import signal
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import zoom

import gandula
from gandula.schemas.pitch import GandulaPitchCoordinateCenter, PredefinedGandulaPitchSize
from gandula.utils.gandula_enhancer import change_pitch_standards
from gandula.utils.pitch_control import PitchControlConfig, PitchControlService

# ── Config ───────────────────────────────────────────────────────────────────
SCHEMA_VERSION = 2
L, W = 105.0, 68.0
PROC = Path("data/processed")
TRACKING_ROOT = Path("data/dados_drive")
OUTDIR = Path("results/dei_per_soa")

XT_GRID_FILE = PROC / "xt_grid_16x12.npy"
CHAINS_FILE  = PROC / "chains_OUT_v2.parquet"
ACTIONS_FILE = PROC / "actions_v2.parquet"
SEASON_OUT   = PROC / "dei_v2_season.parquet"

GAUSS, GRID = 50, (105, 68)
STEP, DELTA = 5, 0.6
# MIN_FRAMES é o nº de frames CRUS (pré-downsample) exigido na janela da SOA.
# v1 usava 75 (~3s @25fps) e descartava ~9% das SOAs (contra-ataques rápidos).
# v2 usa 25 (~1s); após STEP=5 sobram ~5 frames downsampled, acima do mínimo de
# 3 que o gandula.compute_window exige (engine.py: "Too few frames"). Um guard
# pós-downsample (< 3) protege SOAs com frame_ids não-contíguos.
MIN_FRAMES = 25
MIN_DS_FRAMES = 3
# Trava de RAM: SOAs gigantes geram tensores de dezenas de GB. Acima deste nº de
# frames (pós-downsample) reamostra uniformemente. 200 ≈ 40s de jogo.
MAX_DS_FRAMES = 200
# Cap do fator contrafactual d/(1−d): sem cap, d→1 amplifica até 1e6 (auditoria
# item 9). CAP=9.0 ⇒ d=0.9 satura. Configurável via --cap.
CAP = 9.0
# Limiar de gap de tracking p/ o aviso de sanidade do dt (s).
DT_GAP_FACTOR = 0.10

# Grupos posicionais (merge). Não mapeados (ex. raros "F"/"M") → "OTHER".
POS_GROUP = {
    "RCB": "CB", "LCB": "CB", "MCB": "CB", "CB": "CB",
    "RB": "FB", "LB": "FB", "RWB": "FB", "LWB": "FB",
    "LW": "W", "RW": "W", "LM": "W", "RM": "W",
    "DM": "DM", "CM": "CM", "AM": "AM", "CF": "CF", "GK": "GK",
}

# Métricas emitidas por SOA (todas somáveis na temporada).
METRICS = [
    "dei_cont", "dei_credit", "dei_debit",
    "dei_zone",
    "dei_supr", "dei_supr_g2",
    "dei_full", "dei_full_top",
    "dei_pc_only", "dei_xt_only",
    "dei_disc_v2",
]

_PC = None  # PitchControlService lazy (cada processo cria o seu)


def pc_service():
    global _PC
    if _PC is None:
        _PC = PitchControlService(PitchControlConfig(
            grid_x=GRID[0], grid_y=GRID[1], gauss_points=GAUSS, torch_device="cpu"))
    return _PC


# ── IO / orientação (idênticos ao v1, já validados) ──────────────────────────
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
    """Reescala o grid xT (shape [n_rows, n_cols]) para [X, Y] = [gx, gy]."""
    return zoom(xt_grid, (gy / xt_grid.shape[0], gx / xt_grid.shape[1]), order=1).T  # [X,Y]


def roster_maps(mid, meta):
    hid = int(meta["homeTeam"]["id"])
    m = {"home": {}, "away": {}}
    for r in rosters(mid):
        side = "home" if int(r["team"]["id"]) == hid else "away"
        m[side][str(r["shirtNumber"])] = (str(r["player"]["id"]),
                                          r["player"].get("nickname", "?"),
                                          r.get("positionGroupType", "?"))
    return m


# ── processa 1 jogo → DataFrame por (chain, defensor) ─────────────────────────
def process_game(mid, xt_grid, chains, actions, cap=CAP):
    pc = pc_service()
    trk, meta = load_tracking(mid)
    dirs = build_dirs(trk, mid, meta)
    rmap = roster_maps(mid, meta)
    off = {1: float(meta["startPeriod1"]), 2: float(meta["startPeriod2"])}
    home_name, away_name = meta["homeTeam"]["name"], meta["awayTeam"]["name"]
    soas = chains[(chains["match_id"] == mid) & chains["is_soa"]]

    # xt_g / xt_pow / top_mask são constantes (dependem só de GRID) — computa 1x.
    gx, gy = GRID
    xt_g = xt_on_grid(xt_grid, gx, gy)          # [X,Y]
    xt_pow = xt_g ** 2.0
    top_mask = xt_g >= np.percentile(xt_g, 75)  # máscara fixa das células de alto xT

    rows = []
    n_used = n_skip = n_dt_warn = 0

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
        if len(keep) > MAX_DS_FRAMES:
            idx = np.linspace(0, len(keep) - 1, MAX_DS_FRAMES).round().astype(int)
            keep = [keep[i] for i in sorted(set(idx))]
        if len(keep) < MIN_DS_FRAMES:
            n_skip += 1
            continue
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
        if n_d == 0:
            n_skip += 1
            continue

        # ── tempo real (dt) ───────────────────────────────────────────────────
        f2s = win_ds.drop_duplicates("frame_id").set_index("frame_id")["elapsed_seconds"].to_dict()
        t_secs = np.array([f2s[f] for f in res.frame_ids], dtype=float)  # [T]
        if t_secs.size < 2:
            n_skip += 1
            continue
        dt_raw = np.diff(t_secs)                       # [T-1]
        dt_t = np.append(dt_raw, dt_raw[-1])           # [T] (último intervalo repetido)
        # Sanidade: Σdt ≈ janela coberta. Por construção Σdt = coberta + dt_t[-1];
        # avisa se a borda destoar muito (gap de tracking no fim da janela).
        covered = float(t_secs[-1] - t_secs[0])
        sum_dt = float(dt_t.sum())
        if covered > 0 and abs(sum_dt - covered) > DT_GAP_FACTOR * covered + 1.5 * float(np.median(dt_raw)):
            n_dt_warn += 1
        dt_b = dt_t[None, :, None, None]               # [1,T,1,1]

        # ── superfícies de ameaça ─────────────────────────────────────────────
        S_a = a_pc.sum(0)                              # [T,X,Y]
        pcxt = xt_g[None] * S_a                        # [T,X,Y]
        thr = pcxt.sum(axis=(1, 2))                    # [T]
        dthr = np.diff(thr, prepend=thr[0])            # [T]
        wsurf = xt_g[None, :, :] / (xt_g.sum() + 1e-9)                # [1,X,Y] (Abordagem A: xT estático sem S_a)
        ctrl_t = (d_pc * wsurf[None]).sum(axis=(2, 3))               # [P_def,T]

        # ── FLUXO: dei_cont / credit / debit ──────────────────────────────────
        credit_mask = (dthr < 0).astype(float)         # [T]
        debit_mask = (dthr > 0).astype(float)          # [T]
        w_cont = (-dthr) * dt_t                        # [T] base temporal (sinal já incluso)
        dei_cont = (ctrl_t * w_cont[None]).sum(axis=1)                            # [P_def]
        dei_credit = (ctrl_t * (w_cont * credit_mask)[None]).sum(axis=1)          # ≥0
        dei_debit = (ctrl_t * (dthr * dt_t * debit_mask)[None]).sum(axis=1)       # ≥0

        # ── fusão localizada: dei_zone ────────────────────────────────────────
        dei_zone = (ctrl_t * (thr * dt_t)[None]).sum(axis=1)                      # [P_def]

        # ── contrafactual capado: dei_supr / dei_supr_g2 ──────────────────────
        cf = np.minimum(d_pc / np.clip(1.0 - d_pc, 1e-9, None), cap)              # [P_def,T,X,Y]
        gain = S_a[None] * cf                                                     # [P_def,T,X,Y]
        dei_supr = (xt_g[None, None] * gain * dt_b).sum(axis=(1, 2, 3))
        dei_supr_g2 = (xt_pow[None, None] * gain * dt_b).sum(axis=(1, 2, 3))

        # ── ocupação de espaço valioso: dei_full / dei_full_top ───────────────
        wval = xt_g[None, None] * d_pc * dt_b                                     # [P_def,T,X,Y]
        dei_full = wval.sum(axis=(1, 2, 3))
        dei_full_top = (wval * top_mask[None, None]).sum(axis=(1, 2, 3))

        # ── ablações ──────────────────────────────────────────────────────────
        dei_pc_only = (d_pc * dt_b).sum(axis=(1, 2, 3))
        dei_xt_only = np.full(n_d, float((thr * dt_t).sum()) / n_d)

        # ── discreto v2 (cobertura da célula de destino, vizinhança 3×3) ───────
        disc = np.zeros(n_d)
        n_ev_matched = n_ev_skipped = 0
        ev = actions[(actions["match_id"] == mid) & (actions["period"] == period) &
                     (actions["team_id"] == soa["team_id"]) &
                     (actions["start_time"] >= soa["start_time"]) &
                     (actions["start_time"] <= soa["end_time"]) &
                     actions["delta_xt"].notna()]
        for _, e_ in ev.iterrows():
            # célula de DESTINO; janela ±DELTA em torno do END_TIME do evento
            xi = int(np.clip(e_["x_end"] / L * gx, 0, gx - 1))
            yi = int(np.clip(e_["y_end"] / W * gy, 0, gy - 1))
            inw = np.abs(t_secs - (e_["end_time"] - off[period])) <= DELTA
            if not inw.any():
                n_ev_skipped += 1
                continue
            x_idx = np.clip(np.array([xi - 1, xi, xi + 1]), 0, gx - 1)
            y_idx = np.clip(np.array([yi - 1, yi, yi + 1]), 0, gy - 1)
            nbhd = d_pc[:, inw][:, :, x_idx[:, None], y_idx[None, :]]  # [P_def,T_in,3,3]
            cov = nbhd.mean(axis=(1, 2, 3))                            # [P_def]
            disc += float(e_["delta_xt"]) * cov
            n_ev_matched += 1

        # ── metadados da SOA (iguais p/ todos os defensores) ──────────────────
        thr_start, thr_peak, thr_end = float(thr[0]), float(thr.max()), float(thr[-1])
        seconds = sum_dt
        n_frames_used = int(t_secs.size)
        def_team = away_name if att == "home" else home_name

        per_soa = {
            "dei_cont": dei_cont, "dei_credit": dei_credit, "dei_debit": dei_debit,
            "dei_zone": dei_zone, "dei_supr": dei_supr, "dei_supr_g2": dei_supr_g2,
            "dei_full": dei_full, "dei_full_top": dei_full_top,
            "dei_pc_only": dei_pc_only, "dei_xt_only": dei_xt_only,
            "dei_disc_v2": disc,
        }
        for j, pid in enumerate(d_ids):
            side, shirt = pid.split(":")
            real_id, name, pos = rmap[side].get(shirt, ("?", "?", "?"))
            row = {
                "schema_version": SCHEMA_VERSION,
                "match_id": mid, "chain_id": int(soa["chain_id"]), "player_uid": pid,
                "player_id": real_id, "name": name, "pos": pos,
                "def_team": def_team, "atk_team_id": int(soa["team_id"]),
                "seconds": seconds, "n_frames_used": n_frames_used,
                "period": period, "duration": float(soa["duration"]),
                "delta_xt_sum": float(soa["delta_xt_sum"]), "soa_weight": float(soa["soa_weight"]),
                "ended_in_shot": bool(soa["ended_in_shot"]), "ended_in_goal": bool(soa["ended_in_goal"]),
                "thr_start": thr_start, "thr_peak": thr_peak, "thr_end": thr_end,
                "n_ev_matched": n_ev_matched, "n_ev_skipped": n_ev_skipped,
            }
            for mname, arr in per_soa.items():
                row[mname] = float(arr[j])
            rows.append(row)

        n_used += 1

    del trk
    gc.collect()
    return pd.DataFrame(rows), n_used, n_skip, n_dt_warn


def atomic_write(df, path):
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


# ── merge: per-SOA → season por jogador ──────────────────────────────────────
def _weighted_mode_pos(pos_series):
    """Moda ponderada por nº de SOAs (cada linha per-SOA = 1 SOA). Retorna (pos, frac)."""
    vc = pos_series.value_counts()
    return vc.index[0], float(vc.iloc[0] / vc.sum())


def do_merge(min_seconds=0.0, disc_correction=True):
    files = sorted(OUTDIR.glob("*.parquet"))
    if not files:
        print("Nenhum parquet por SOA em", OUTDIR); return
    full = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"Carregadas {len(full):,} linhas por-SOA de {full['match_id'].nunique()} jogos "
          f"({full['chain_id'].nunique()} chains, {full['player_id'].nunique()} jogadores).")

    # ── correção de desfecho do dei_disc_v2 (presença ≠ sucesso) ──────────────
    # O dei_disc credita COBERTURA do destino de eventos perigosos, não sucesso no
    # duelo. Uma SOA que termina em GOL credita falsamente quem cobria a zona de
    # onde saiu o gol (caso Semedo: maior disc da SOA, e foi quem furou a bola).
    # Penalizamos invertendo o sinal do dei_disc nessas SOAs antes de agregar.
    if disc_correction:
        gmask = full["ended_in_goal"].astype(bool)
        full["dei_disc_v2"] = np.where(gmask, -full["dei_disc_v2"], full["dei_disc_v2"])
        print(f"Correção de desfecho dei_disc_v2: {int(gmask.sum())} linhas-SOA de gol "
              f"penalizadas (sinal invertido).")
    else:
        print("dei_disc_v2 SEM correção de desfecho (--raw-disc).")

    # ── agregação por jogador-temporada ──────────────────────────────────────
    g = full.groupby("player_id")
    season = g[METRICS + ["seconds"]].sum()
    season["n_soas"] = g.size()
    season["jogos"] = g["match_id"].nunique()
    season["name"] = g["name"].first()
    season["threat_faced"] = season["dei_xt_only"]   # Σ dei_xt_only = ameaça enfrentada

    # pos = moda ponderada por n_soas + flag multi_pos
    pos_info = full.groupby("player_id")["pos"].apply(_weighted_mode_pos)
    season["pos"] = pos_info.apply(lambda t: t[0])
    season["pos_frac"] = pos_info.apply(lambda t: t[1])
    season["multi_pos"] = season["pos_frac"] < 0.60
    season["pos_group"] = season["pos"].map(POS_GROUP).fillna("OTHER")
    season["is_gk"] = season["pos"] == "GK"

    season = season.reset_index()

    # ── filtro de exposição ──────────────────────────────────────────────────
    n_before = len(season)
    if min_seconds > 0:
        season = season[season["seconds"] >= min_seconds].reset_index(drop=True)
        print(f"Filtro --min-seconds {min_seconds:g}: {n_before} → {len(season)} jogadores.")

    # ── normalizações ────────────────────────────────────────────────────────
    sec = season["seconds"].replace(0, np.nan)
    nso = season["n_soas"].replace(0, np.nan)
    thr = season["threat_faced"].replace(0, np.nan)
    for m in METRICS:
        season[f"{m}_per_sec"] = season[m] / sec
        season[f"{m}_per_soa"] = season[m] / nso
        season[f"{m}_per_threat"] = season[m] / thr

    # ── z-score dentro do grupo posicional (sobre _per_sec) ───────────────────
    # GK é um grupo próprio ⇒ não polui os z-scores das posições de linha.
    for m in METRICS:
        col = f"{m}_per_sec"
        grp = season.groupby("pos_group")[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").replace(0, np.nan)
        season[f"{m}_per_sec_z"] = (season[col] - mu) / sd

    season.to_parquet(SEASON_OUT, index=False)
    print(f"Salvo {SEASON_OUT}  ({len(season)} jogadores, {len(season.columns)} colunas).")
    print("Grupos posicionais:", season["pos_group"].value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0, help="índice da fatia (0..nshards-1)")
    ap.add_argument("--nshards", type=int, default=1, help="número de fatias/processos")
    ap.add_argument("--merge", action="store_true", help="só junta os per-SOA e sai")
    ap.add_argument("--min-seconds", type=float, default=0.0, help="filtro de exposição no merge")
    ap.add_argument("--cap", type=float, default=CAP, help="cap do fator contrafactual d/(1−d)")
    ap.add_argument("--games", type=str, default="", help="lista de match_ids (vírgula) p/ rodar só esses")
    ap.add_argument("--game-timeout", type=int, default=0,
                    help="timeout por jogo em segundos (0 = desativado). Se estourar, pula o jogo.")
    ap.add_argument("--raw-disc", action="store_true",
                    help="no merge, NÃO aplica a correção de desfecho do dei_disc_v2")
    args = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    if args.merge:
        do_merge(min_seconds=args.min_seconds, disc_correction=not args.raw_disc); return

    nthr = os.environ.get("DEI_THREADS")
    if nthr:
        try:
            import torch
            torch.set_num_threads(int(nthr))
            print(f"[shard {args.shard}] torch threads limitado a {nthr}", flush=True)
        except Exception as exc:
            print(f"[shard {args.shard}] aviso: não limitou threads ({exc})", flush=True)

    xt_grid = np.load(XT_GRID_FILE)
    chains = pd.read_parquet(CHAINS_FILE)
    actions = pd.read_parquet(ACTIONS_FILE)
    print(f"xt_grid {xt_grid.shape} | chains {len(chains):,} ({int(chains['is_soa'].sum()):,} SOAs) "
          f"| actions {len(actions):,}", flush=True)

    if args.games:
        all_games = [int(x) for x in args.games.split(",") if x.strip()]
    else:
        all_games = sorted(int(d.name) for d in TRACKING_ROOT.iterdir()
                           if d.is_dir() and d.name.isdigit())
    mine = [g for i, g in enumerate(all_games) if i % args.nshards == args.shard]
    todo = [g for g in mine if not (OUTDIR / f"{g}.parquet").exists()]
    print(f"[shard {args.shard}/{args.nshards}] meus={len(mine)} "
          f"feitos={len(mine)-len(todo)} a fazer={len(todo)}", flush=True)

    try:
        from tqdm.auto import tqdm
        it = tqdm(todo, desc=f"shard{args.shard}", unit="jogo", disable=not sys.stderr.isatty())
    except Exception:
        it = todo

    # timeout por jogo via SIGALRM (Linux, main thread) — só com nshards=1
    use_timeout = args.game_timeout > 0
    if use_timeout and args.nshards > 1:
        print(f"[shard {args.shard}] aviso: --game-timeout ignorado com nshards>1 "
              f"(SIGALRM só funciona no processo principal de cada shard).", flush=True)

    def _on_timeout(signum, frame):
        raise TimeoutError(f"jogo excedeu {args.game_timeout}s")

    if use_timeout:
        signal.signal(signal.SIGALRM, _on_timeout)

    for mid in it:
        if use_timeout:
            signal.alarm(args.game_timeout)
        try:
            df, n_used, n_skip, n_dt_warn = process_game(mid, xt_grid, chains, actions, cap=args.cap)
            atomic_write(df, OUTDIR / f"{mid}.parquet")
            print(f"  [{args.shard}] jogo {mid}: {len(df)} linhas, "
                  f"SOAs ok={n_used} skip={n_skip} dt_warn={n_dt_warn}", flush=True)
        except TimeoutError as exc:
            print(f"  [{args.shard}] TIMEOUT jogo {mid}: {exc} — pulando.",
                  file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"  [{args.shard}] FALHA jogo {mid}: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
        finally:
            if use_timeout:
                signal.alarm(0)   # cancela o alarme pendente
        gc.collect()

    print(f"[shard {args.shard}] concluído.", flush=True)


if __name__ == "__main__":
    main()

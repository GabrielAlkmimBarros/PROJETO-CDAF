"""Roda o pipeline DEI CORRIGIDO (opção B: tracking canonicalizado p/ ataque->+x)
e valida a orientação (residuo da bola eventos x tracking) numa unica passada.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from scipy.ndimage import zoom

import gandula
from gandula.schemas.pitch import (
    GandulaPitchCoordinateCenter,
    PredefinedGandulaPitchSize,
)
from gandula.utils.gandula_enhancer import change_pitch_standards
from gandula.utils.pitch_control import PitchControlConfig, PitchControlService

L, W = 105.0, 68.0
RAW = Path("data/raw")
PROC = Path("data/processed")
GAUSS_POINTS = 50
GRID = (105, 68)
MIN_FRAMES = 75
STEP = 5
DELTA = 0.6

xt_grid = np.load(PROC / "xt_grid.npy")
chains = pd.read_parquet(PROC / "chains_OUT.parquet")
actions_df = pd.read_parquet(PROC / "actions.parquet")
MATCHES = sorted(int(d.name) for d in RAW.iterdir() if d.is_dir())
soas_all = chains[chains["is_soa"] & chains["match_id"].isin(MATCHES)].reset_index(drop=True)

players = {int(p["id"]): (p.get("nickname") or "?", p.get("positionGroupType") or "?")
           for p in json.load(open("event_data/2024-2025/players.json"))}

pc = PitchControlService(PitchControlConfig(grid_x=GRID[0], grid_y=GRID[1],
                                            gauss_points=GAUSS_POINTS, torch_device="cpu"))


def load_tracking(mid):
    md = RAW / str(mid)
    frames = gandula.get_frames(str(md), mid)
    meta_df, pb = gandula.pff_frames_to_dataframe(frames)
    _, pb = change_pitch_standards(
        (meta_df, pb), PredefinedGandulaPitchSize(type="meters"),
        GandulaPitchCoordinateCenter.BOTTOM_LEFT_CORNER)
    pb = pb.copy()
    pb["player_uid"] = pb["team"].astype(str) + ":" + pb["shirt"].astype(str)
    pb = pb[["frame_id", "period", "elapsed_seconds", "team",
             "player_uid", "x", "y", "ball_x", "ball_y"]]
    meta = json.loads((md / "metadata.json").read_text())
    return pb, meta


def attack_side(soa, meta):
    hid, aid = int(meta["homeTeam"]["id"]), int(meta["awayTeam"]["id"])
    return "home" if soa["team_id"] == hid else "away"


def build_dirs(trk, mid, meta):
    hid = int(meta["homeTeam"]["id"])
    rost = json.load(open(RAW / str(mid) / "rosters.json"))
    gk = {"home": set(), "away": set()}
    for r in rost:
        if r.get("positionGroupType") == "GK":
            side = "home" if int(r["team"]["id"]) == hid else "away"
            gk[side].add(str(r["shirtNumber"]))
    dirs = {}
    for period in (1, 2):
        sub = trk[trk["period"] == period]
        sh = sub["player_uid"].str.split(":").str[1]
        for side in ("home", "away"):
            mask = (sub["team"] == side) & sh.isin(gk[side])
            gkx = sub.loc[mask, "x"].mean()
            dirs[(period, side)] = -1 if gkx > L / 2 else +1
    return dirs


def canon(win, d):
    if d > 0:
        return win
    w = win.copy()
    w["x"] = L - w["x"]; w["y"] = W - w["y"]
    w["ball_x"] = L - w["ball_x"]; w["ball_y"] = W - w["ball_y"]
    return w


def window(soa, trk, meta):
    p = int(soa["period"])
    off = float(meta["startPeriod1"] if p == 1 else meta["startPeriod2"])
    s, e = soa["start_time"] - off, soa["end_time"] - off
    m = (trk["period"] == p) & (trk["elapsed_seconds"] >= s) & (trk["elapsed_seconds"] <= e)
    return trk.loc[m].copy(), off


def soa_events(soa):
    a = actions_df
    return a[(a["match_id"] == soa["match_id"]) & (a["period"] == soa["period"]) &
             (a["team_id"] == soa["team_id"]) & (a["start_time"] >= soa["start_time"]) &
             (a["start_time"] <= soa["end_time"])].sort_values("start_time").copy()


dei_cont = defaultdict(float)
dei_disc = defaultdict(float)
n_used = n_skip = 0
val_dx, val_dy = [], []   # residuo bola COM rotacao

for mid in MATCHES:
    trk, meta = load_tracking(mid)
    dirs = build_dirs(trk, mid, meta)
    print(f"[{mid}] {meta['homeTeam']['name']} x {meta['awayTeam']['name']}  dirs="
          + " ".join(f"P{p}{s}={dirs[(p,s)]:+d}" for p in (1,2) for s in ("home","away")),
          flush=True)

    # tabela bola por frame (raw) p/ validacao
    ball = trk.drop_duplicates("frame_id").set_index("frame_id")

    soas_g = soas_all[soas_all["match_id"] == mid]
    for _, soa in soas_g.iterrows():
        win, off = window(soa, trk, meta)
        if win["frame_id"].nunique() < MIN_FRAMES:
            n_skip += 1
            continue
        ufr = sorted(win["frame_id"].unique())
        win_ds = win[win["frame_id"].isin(ufr[::STEP])].copy()
        att = attack_side(soa, meta)
        d = dirs[(int(soa["period"]), att)]

        # ---- validacao bola (antes de canonicalizar win_ds) ----
        evv = soa_events(soa)
        for _, e in evv.iterrows():
            t = e["start_time"] - off
            cand = ball[ball["period"] == int(soa["period"])]["elapsed_seconds"]
            if cand.empty:
                continue
            fid = (cand - t).abs().idxmin()
            if abs(cand.loc[fid] - t) > 0.2:
                continue
            bx, by = ball.loc[fid, "ball_x"], ball.loc[fid, "ball_y"]
            if pd.isna(bx):
                continue
            bx_c, by_c = (L - bx, W - by) if d < 0 else (bx, by)
            val_dx.append(abs(e["x"] - bx_c)); val_dy.append(abs(e["y"] - by_c))

        # ---- DEI ----
        win_ds = canon(win_ds, d)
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
        gx, gy = res.team_control_numpy().shape[1:]
        xt_xy = zoom(xt_grid, (gy / xt_grid.shape[0], gx / xt_grid.shape[1]), order=1).T

        a_tot = a_pc.sum(0)
        pcxt = xt_xy[None] * a_tot
        thr = pcxt.sum(axis=(1, 2))
        dthr = np.diff(thr, prepend=thr[0])
        wsurf = pcxt / (pcxt.sum(axis=(1, 2), keepdims=True) + 1e-9)
        # responsabilidade = CONTROLE ABSOLUTO do defensor (não a fração relativa
        # PC_def_j/ΣPC_def): um CF isolado, com controle ~0 na zona de ameaça,
        # contribui ~0 — elimina o artefato do atacante "responsável" por zonas vazias.
        ctrl_t = (d_pc * wsurf[None]).sum(axis=(2, 3))      # [P_def, T]
        dei_c = -np.sum(dthr[None] * ctrl_t, axis=1)
        for pid, v in zip(d_ids, dei_c):
            dei_cont[(mid, pid)] += float(v)

        f2s = win_ds.drop_duplicates("frame_id").set_index("frame_id")["elapsed_seconds"].to_dict()
        tsec = np.array([f2s[f] for f in res.frame_ids])
        ev = soa_events(soa).copy()
        ev["t_track"] = ev["start_time"] - off
        for _, e in ev.iterrows():
            xi = int(np.clip(e["x"] / L * gx, 0, gx - 1))
            yi = int(np.clip(e["y"] / W * gy, 0, gy - 1))
            inw = np.abs(tsec - e["t_track"]) <= DELTA
            if not inw.any():
                continue
            xt_e = float(xt_xy[xi, yi])
            for j, pid in enumerate(d_ids):
                dei_disc[(mid, pid)] += xt_e * (1.0 - d_pc[j, inw, xi, yi].mean())
        n_used += 1

print(f"\nSOAs usadas: {n_used}  puladas: {n_skip}")
print(f"VALIDACAO bola (COM rotacao): mediana |dx|={np.median(val_dx):.2f}m  "
      f"|dy|={np.median(val_dy):.2f}m  (n={len(val_dx)})")

# ranking com nomes
rows = []
roster_cache = {}
for (mid, pid), v in dei_cont.items():
    if mid not in roster_cache:
        roster_cache[mid] = (json.load(open(RAW / str(mid) / "rosters.json")),
                             json.loads((RAW / str(mid) / "metadata.json").read_text()))
    rost, meta = roster_cache[mid]
    side, shirt = pid.split(":")
    tid = meta["homeTeam"]["id"] if side == "home" else meta["awayTeam"]["id"]
    entry = next((x for x in rost if x["team"]["id"] == tid and x["shirtNumber"] == shirt), None)
    name = entry["player"]["nickname"] if entry else "?"
    pos = entry.get("positionGroupType", "?") if entry else "?"
    team = meta["homeTeam"]["name"] if side == "home" else meta["awayTeam"]["name"]
    rows.append({"match_id": mid, "uid": pid, "name": name, "pos": pos, "team": team,
                 "dei_cont": v, "dei_disc": dei_disc.get((mid, pid), 0.0)})
df = pd.DataFrame(rows).sort_values("dei_cont", ascending=False)
df.to_parquet(PROC / "dei_results.parquet", index=False)

print("\n===== TOP 15 DEI CONTINUO (CORRIGIDO) =====")
for _, r in df.head(15).iterrows():
    print(f"{r['name']:<22s} {r['pos']:>4s} {r['team']:<18s} cont={r['dei_cont']:+.3f} disc={r['dei_disc']:+.3f}")

print("\n===== distribuicao por grupo de posicao (top depende da posicao?) =====")
def grp(p):
    if p in ("GK",): return "GK"
    if p in ("LCB","RCB","CB","LB","RB","LWB","RWB"): return "DEF"
    if p in ("CDM","CM","LCM","RCM","AM","LM","RM","DM"): return "MID"
    return "ATK"
df["grupo"] = df["pos"].map(grp)
print(df.groupby("grupo")["dei_cont"].agg(["mean","count"]).round(3).to_string())

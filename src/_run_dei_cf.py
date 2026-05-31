"""DEI por SUPRESSÃO MARGINAL (contrafactual) + validação da aproximação analítica.

Métrica (maior=melhor):
    dei_supr_j = Σ_t Σ_xy xT(x,y) · [PC_atk_sem_j − PC_atk_com_j]

Aproximação analítica (frações PPCF somam ~1 por célula):
    ΔPC_atk ≈ PC_atk · PC_def_j / (1 − PC_def_j)      (limitado por PC_def_j)

Estrutura ROBUSTA:
  1) passo principal (barato) em todas as SOAs → SALVA parquet + ranking;
  2) validação isolada em poucas SOAs CURTAS (recomputa PPCF sem o jogador),
     liberando memória entre chamadas (evita OOM das SOAs longas).
"""
import json, gc
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from scipy.ndimage import zoom

import gandula
from gandula.schemas.pitch import GandulaPitchCoordinateCenter, PredefinedGandulaPitchSize
from gandula.utils.gandula_enhancer import change_pitch_standards
from gandula.utils.pitch_control import PitchControlConfig, PitchControlService

L, W = 105.0, 68.0
RAW, PROC = Path("data/raw"), Path("data/processed")
GAUSS, GRID = 50, (105, 68)
MIN_FRAMES, STEP, DELTA = 75, 5, 0.6

xt_grid = np.load(PROC / "xt_grid.npy")
chains = pd.read_parquet(PROC / "chains_OUT.parquet")
actions_df = pd.read_parquet(PROC / "actions.parquet")
MATCHES = sorted(int(d.name) for d in RAW.iterdir() if d.is_dir())
soas_all = chains[chains["is_soa"] & chains["match_id"].isin(MATCHES)].reset_index(drop=True)
pc = PitchControlService(PitchControlConfig(grid_x=GRID[0], grid_y=GRID[1],
                                            gauss_points=GAUSS, torch_device="cpu"))


def load_tracking(mid):
    md = RAW / str(mid)
    frames = gandula.get_frames(str(md), mid)
    meta_df, pb = gandula.pff_frames_to_dataframe(frames)
    _, pb = change_pitch_standards((meta_df, pb), PredefinedGandulaPitchSize(type="meters"),
                                   GandulaPitchCoordinateCenter.BOTTOM_LEFT_CORNER)
    pb = pb.copy()
    pb["player_uid"] = pb["team"].astype(str) + ":" + pb["shirt"].astype(str)
    pb = pb[["frame_id", "period", "elapsed_seconds", "team",
             "player_uid", "x", "y", "ball_x", "ball_y"]]
    return pb, json.loads((md / "metadata.json").read_text())


def attack_side(soa, meta):
    return "home" if soa["team_id"] == int(meta["homeTeam"]["id"]) else "away"


def build_dirs(trk, mid, meta):
    hid = int(meta["homeTeam"]["id"])
    rost = json.load(open(RAW / str(mid) / "rosters.json"))
    gk = {"home": set(), "away": set()}
    for r in rost:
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


def window(soa, trk, meta):
    p = int(soa["period"])
    off = float(meta["startPeriod1"] if p == 1 else meta["startPeriod2"])
    s, e = soa["start_time"] - off, soa["end_time"] - off
    m = (trk["period"] == p) & (trk["elapsed_seconds"] >= s) & (trk["elapsed_seconds"] <= e)
    return trk.loc[m].copy()


def xt_on_grid(gx, gy):
    return zoom(xt_grid, (gy / xt_grid.shape[0], gx / xt_grid.shape[1]), order=1).T  # [X,Y]


# ════════════════════════════════════════════════════════════════════════════
# 1) PASSO PRINCIPAL — supressão analítica em TODAS as SOAs
# ════════════════════════════════════════════════════════════════════════════
acc = defaultdict(lambda: defaultdict(float))
n_soas_def = defaultdict(int)
n_used = n_skip = 0
# guarda, por jogo, candidatas CURTAS p/ validar depois: (mid, soa, n_frames_ds)
short_candidates = []

for mid in MATCHES:
    trk, meta = load_tracking(mid)
    dirs = build_dirs(trk, mid, meta)
    print(f"[{mid}] {meta['homeTeam']['name']} x {meta['awayTeam']['name']}", flush=True)
    for _, soa in soas_all[soas_all["match_id"] == mid].iterrows():
        win = window(soa, trk, meta)
        nfr = win["frame_id"].nunique()
        if nfr < MIN_FRAMES:
            n_skip += 1
            continue
        ufr = sorted(win["frame_id"].unique())
        win_ds = win[win["frame_id"].isin(ufr[::STEP])].copy()
        att = attack_side(soa, meta)
        win_ds = canon(win_ds, dirs[(int(soa["period"]), att)])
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
        xt_g = xt_on_grid(gx, gy)

        S_a = a_pc.sum(0)
        gain = S_a[None] * d_pc / np.clip(1.0 - d_pc, 1e-6, None)
        dei_supr = (xt_g[None, None] * gain).sum(axis=(1, 2, 3))
        dei_full = (xt_g[None, None] * d_pc).sum(axis=(1, 2, 3))
        for j, pid in enumerate(d_ids):
            acc[(mid, pid)]["dei_supr"] += float(dei_supr[j])
            acc[(mid, pid)]["dei_full"] += float(dei_full[j])
            n_soas_def[(mid, pid)] += 1

        n_ds = len(ufr[::STEP])
        if n_ds <= 20:                       # só SOAs curtas viram candidatas
            short_candidates.append((mid, soa, n_ds))
        n_used += 1
    del trk; gc.collect()

print(f"\nSOAs usadas: {n_used}  puladas: {n_skip}")

# ── resolver posições + salvar JÁ (resultados protegidos) ────────────────────
rc = {}
def info(mid, pid):
    if mid not in rc:
        rc[mid] = (json.load(open(RAW / str(mid) / "rosters.json")),
                   json.loads((RAW / str(mid) / "metadata.json").read_text()))
    rost, meta = rc[mid]; side, sh = pid.split(":")
    tid = meta["homeTeam"]["id"] if side == "home" else meta["awayTeam"]["id"]
    e = next((x for x in rost if x["team"]["id"] == tid and x["shirtNumber"] == sh), None)
    tm = meta["homeTeam"]["name"] if side == "home" else meta["awayTeam"]["name"]
    return (e["player"]["nickname"] if e else "?", e.get("positionGroupType", "?") if e else "?", tm)

rows = []
for (mid, pid), m in acc.items():
    n = n_soas_def[(mid, pid)]
    nm, pos, tm = info(mid, pid)
    rows.append({"match_id": mid, "player_uid": pid, "name": nm, "pos": pos, "team": tm,
                 "n_soas": n,
                 "dei_supr_per_soa": m["dei_supr"] / n if n else 0.0,
                 "dei_full_per_soa": m["dei_full"] / n if n else 0.0})
df = pd.DataFrame(rows)
df.to_parquet(PROC / "dei_cf_results.parquet", index=False)
print(f"SALVO: {PROC/'dei_cf_results.parquet'} ({len(df)} linhas)")

out = df[(df["n_soas"] >= 10) & (df["pos"] != "GK")]
print("\n=== TOP 15 por SUPRESSÃO MARGINAL por SOA (sem GK, ≥10 SOAs) ===")
for _, r in out.sort_values("dei_supr_per_soa", ascending=False).head(15).iterrows():
    print(f"{r['name']:<22s} {r['pos']:>4s} {r['team']:<17s} "
          f"supr/soa={r['dei_supr_per_soa']:.3f}  full/soa={r['dei_full_per_soa']:.0f}  n={int(r['n_soas'])}")

def grp(p):
    if p == "GK": return "GK"
    if p in ("LB", "RB", "LWB", "RWB"): return "FB"
    if p in ("CB", "LCB", "RCB", "MCB"): return "CB"
    if p in ("CDM", "CM", "LCM", "RCM", "AM", "LM", "RM", "DM"): return "MID"
    return "ATK"
df["grupo"] = df["pos"].map(grp)
print("\n=== média por grupo (≥10 SOAs) — CB vs FB é o teste de justiça ===")
g = df[df["n_soas"] >= 10].groupby("grupo")
print(pd.DataFrame({"supr_per_soa": g["dei_supr_per_soa"].mean().round(3),
                    "full_per_soa": g["dei_full_per_soa"].mean().round(0),
                    "n": g.size()}).to_string())

# ════════════════════════════════════════════════════════════════════════════
# 2) VALIDAÇÃO — contrafactual REAL em poucas SOAs CURTAS (guarda memória)
# ════════════════════════════════════════════════════════════════════════════
print("\n=== VALIDAÇÃO (contrafactual real vs aproximado, SOAs curtas) ===", flush=True)
short_candidates.sort(key=lambda t: t[2])         # mais curtas primeiro
sample = short_candidates[:6]
val_pairs = []
trk_cache = {}
try:
    for mid, soa, n_ds in sample:
        if mid not in trk_cache:
            trk_cache.clear(); gc.collect()
            trk_cache[mid] = load_tracking(mid)
        trk, meta = trk_cache[mid]
        dirs = build_dirs(trk, mid, meta)
        att = attack_side(soa, meta)
        win = window(soa, trk, meta)
        ufr = sorted(win["frame_id"].unique())
        win_ds = canon(win[win["frame_id"].isin(ufr[::STEP])].copy(),
                       dirs[(int(soa["period"]), att)])
        res = pc.compute_window(win_ds, attacking_team=att)
        ppc = res.player_control
        if hasattr(ppc, "detach"):
            ppc = ppc.detach().cpu().numpy()
        na = len(res.attacking_player_ids)
        a_pc, d_pc = ppc[:na], ppc[na:]
        d_ids = res.defending_player_ids
        gx, gy = res.team_control_numpy().shape[1:]
        xt_g = xt_on_grid(gx, gy)
        S_a_full = res.team_control_numpy()
        S_a = a_pc.sum(0)
        base_frames = list(res.frame_ids)
        for j, pid in enumerate(d_ids):
            aprox = float((xt_g[None, None] *
                           (S_a[None] * d_pc[j:j+1] / np.clip(1.0 - d_pc[j:j+1], 1e-6, None))
                           ).sum())
            res_j = pc.compute_window(win_ds[win_ds["player_uid"] != pid], attacking_team=att)
            if list(res_j.frame_ids) == base_frames:
                real = float((xt_g[None] * (res_j.team_control_numpy() - S_a_full)).sum())
                val_pairs.append((aprox, real))
            del res_j; gc.collect()
        print(f"  validada SOA do jogo {mid} (n_ds={n_ds}), pares acumulados={len(val_pairs)}", flush=True)
        del res; gc.collect()
except Exception as exc:
    print(f"  validação interrompida: {type(exc).__name__}: {exc}")

if len(val_pairs) > 2:
    va = np.array([p[0] for p in val_pairs]); vr = np.array([p[1] for p in val_pairs])
    r = np.corrcoef(va, vr)[0, 1]
    mask = np.abs(vr) > 1e-6
    relerr = np.median(np.abs(va[mask] - vr[mask]) / np.abs(vr[mask]))
    print(f"\n  n pares           : {len(va)}")
    print(f"  correlação aprox×real : {r:.4f}")
    print(f"  erro relativo mediano : {relerr*100:.1f}%")
    print(f"  razão mediana aprox/real: {np.median(va[mask]/vr[mask]):.3f}")
else:
    print("  poucos pares para estatística.")
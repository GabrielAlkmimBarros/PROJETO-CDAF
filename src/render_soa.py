#!/usr/bin/env python3
"""render_soa.py — Renderiza uma SOA para *comprovar* o DEI visualmente.

Gera, para UMA SOA (match_id + chain_id):
  1) "campinho" animado com OVERLAY do DEI — campo + jogadores + ball, a superfície
     de ameaça (pcxt = xt_g · controle do ataque) como heatmap, e o valor de DEI
     do defensor escolhido CORRENDO quadro a quadro (curva embaixo). Mostra a
     métrica trabalhando: o zagueiro encolhendo o espaço perigoso.
  2) clipe do vídeo de broadcast (HLS→MP4) na mesma janela (código fornecido).
  3) (opcional) os dois lado a lado, sincronizados, via ffmpeg hstack.

ARQUITETURA — por que está dividido assim:
  • A MATEMÁTICA das superfícies (idêntica ao dei_runner_v2, linhas 285-338) é pura
    numpy → `compute_frames(...)`. Roda em qualquer lugar, validável com sintético.
  • O CARREGAMENTO de tracking + pitch control depende de `gandula` → fica isolado
    em `load_real_soa(...)`, que faz import tardio de `dei_runner_v2`. Só roda na
    máquina que tem os dados crus (data/dados_drive) e o gandula instalado.
  • O VÍDEO (HLS) depende de ffmpeg + acesso ao servidor de vídeo + metadata.

Por isso há um modo `--synthetic`: fabrica uma SOA plausível e exercita animação +
escrita de arquivo SEM gandula/ffmpeg/dados — é como validamos a lógica localmente.

Uso (máquina COM dados):
  python src/render_soa.py --match 32047 --chain 15265 --metric dei_cont
  python src/render_soa.py --match 32047 --chain 15265 --video --side-by-side \
      --video-url "<page-ou-m3u8>"        # broadcast + side-by-side

Uso (validação, qualquer máquina):
  python src/render_soa.py --synthetic --out-dir results/render_demo
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle, Circle, Arc

# ── constantes (espelham o runner; mantidas locais p/ não importar gandula) ───
L, W   = 105.0, 68.0
GRID   = (105, 68)
CAP_DEFAULT = 3.0
RUN_METRICS = ("dei_cont", "dei_supr_g2", "dei_zone")  # métricas de fluxo c/ acúmulo por frame


# ════════════════════════════════════════════════════════════════════════════
# MATEMÁTICA PURA — superfícies + DEI acumulado por frame (ref. dei_runner_v2)
# ════════════════════════════════════════════════════════════════════════════
def compute_frames(a_pc, d_pc, xt_g, t_secs, j, cap=CAP_DEFAULT):
    """Replica as superfícies do runner e devolve, por frame, o necessário p/ animar.

    a_pc : [Na, T, X, Y]  controle de quadra do ATAQUE (por jogador)
    d_pc : [Nd, T, X, Y]  controle de quadra da DEFESA (por jogador)
    xt_g : [X, Y]         grid xT reescalado
    t_secs : [T]          tempo real (period-clock) de cada frame
    j : int               índice do defensor escolhido em d_pc
    Retorna dict com heatmaps por frame e o DEI acumulado do defensor j.
    """
    a_pc = np.asarray(a_pc, dtype=float)
    d_pc = np.asarray(d_pc, dtype=float)
    T = a_pc.shape[1]

    # dt real (último intervalo repetido na borda) — igual ao runner
    t_secs = np.asarray(t_secs, dtype=float)
    if T >= 2:
        dt_raw = np.diff(t_secs)
        dt_t = np.append(dt_raw, dt_raw[-1])
    else:
        dt_t = np.ones(T)

    xt_pow = xt_g ** 2.0

    S_a   = a_pc.sum(0)                                   # [T,X,Y]
    pcxt  = xt_g[None] * S_a                              # [T,X,Y]  superfície de AMEAÇA
    thr   = pcxt.sum(axis=(1, 2))                         # [T]
    dthr  = np.diff(thr, prepend=thr[0])                  # [T]
    wsurf = xt_g[None, :, :] / (xt_g.sum() + 1e-9)        # [1,X,Y]
    ctrl_t = (d_pc * wsurf[None]).sum(axis=(2, 3))        # [Nd,T]

    # contribuições POR FRAME do defensor j (cumsum = valor "correndo")
    w_cont = (-dthr) * dt_t
    per_cont = ctrl_t[j] * w_cont                                            # [T]
    per_zone = ctrl_t[j] * (thr * dt_t)                                      # [T]
    cf_j = np.minimum(d_pc[j] / np.clip(1.0 - d_pc[j], 1e-9, None), cap)     # [T,X,Y]
    per_supr_g2 = (xt_pow[None] * S_a * cf_j).sum(axis=(1, 2)) * dt_t        # [T]

    running = {
        "dei_cont":    np.cumsum(per_cont),
        "dei_zone":    np.cumsum(per_zone),
        "dei_supr_g2": np.cumsum(per_supr_g2),
    }
    return {
        "T": T, "t_rel": t_secs - t_secs[0],
        "thr_heat": pcxt,            # [T,X,Y]
        "def_ctrl_heat": d_pc[j],    # [T,X,Y]
        "thr": thr, "running": running, "ctrl_t_j": ctrl_t[j],
    }


# ════════════════════════════════════════════════════════════════════════════
# ANIMAÇÃO — campinho + heatmap + curva de DEI correndo
# ════════════════════════════════════════════════════════════════════════════
def _draw_pitch(ax):
    ax.add_patch(Rectangle((0, 0), L, W, fill=False, ec="#444", lw=1.4))
    ax.plot([L / 2, L / 2], [0, W], color="#444", lw=1.0)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, fill=False, ec="#444", lw=1.0))
    for x0 in (0, L - 16.5):
        ax.add_patch(Rectangle((x0, W / 2 - 20.16), 16.5, 40.32, fill=False, ec="#444", lw=1.0))
    ax.set_xlim(-2, L + 2); ax.set_ylim(-2, W + 2)
    ax.set_aspect("equal"); ax.axis("off")


def animate_campinho(data, out_path, metric="dei_cont", fps=10, dpi=110):
    """data: dict de render (ver build_* abaixo). Salva MP4 (ffmpeg) ou GIF (pillow)."""
    T = data["T"]
    thr_heat = data["thr_heat"]
    hmax = float(thr_heat.max()) or 1.0
    run = data["running"][metric]
    rmin, rmax = float(np.min(run)), float(np.max(run))
    pad = (rmax - rmin) * 0.1 or 1e-6

    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.18)
    axp = fig.add_subplot(gs[0]); axc = fig.add_subplot(gs[1])
    _draw_pitch(axp)

    im = axp.imshow(thr_heat[0].T, origin="lower", extent=[0, L, 0, W],
                    cmap="Reds", alpha=0.6, vmin=0, vmax=hmax, zorder=1)
    sc_att = axp.scatter([], [], s=70, c="#1f4e79", ec="white", lw=0.8, zorder=3, label="ataque")
    sc_def = axp.scatter([], [], s=70, c="#888", ec="white", lw=0.8, zorder=3, label="defesa")
    sc_cho = axp.scatter([], [], s=180, facecolors="none", ec="#d4a017", lw=2.6, zorder=4)
    sc_ball = axp.scatter([], [], s=40, c="black", zorder=5)
    title = axp.set_title("", fontsize=11, fontweight="bold")

    axc.set_xlim(0, max(data["t_rel"][-1], 1e-3)); axc.set_ylim(rmin - pad, rmax + pad)
    axc.set_xlabel("tempo na SOA (s)", fontsize=9)
    axc.set_ylabel(f"{metric}\nacumulado", fontsize=8)
    axc.grid(alpha=0.25)
    (line,) = axc.plot([], [], color="#c0392b", lw=2)
    vmark = axc.axvline(0, color="#d4a017", lw=1.2, alpha=0.7)
    for (te, lab) in data.get("events", []):
        axc.axvline(te, color="#1a7a4a", ls="--", lw=1.0, alpha=0.6)

    def update(t):
        im.set_data(thr_heat[t].T)
        att = data["att_xy"][t]; dfd = data["def_xy"][t]; ball = data["ball_xy"][t]
        sc_att.set_offsets(att if len(att) else np.empty((0, 2)))
        sc_def.set_offsets(dfd if len(dfd) else np.empty((0, 2)))
        sc_cho.set_offsets(np.array([data["chosen_xy"][t]]))
        sc_ball.set_offsets(np.array([ball]))
        line.set_data(data["t_rel"][: t + 1], run[: t + 1])
        vmark.set_xdata([data["t_rel"][t], data["t_rel"][t]])
        title.set_text(f"{data['chosen_name']} ({data['chosen_pos']}) — {data['def_team']}\n"
                       f"{metric} acumulado: {run[t]:+.4f}   ·   t={data['t_rel'][t]:.1f}s")
        return im, sc_att, sc_def, sc_cho, sc_ball, line, vmark, title

    anim = animation.FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=False)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if animation.writers.is_available("ffmpeg") and out_path.suffix == ".mp4":
        anim.save(out_path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=dpi)
    else:
        gif = out_path.with_suffix(".gif")
        anim.save(gif, writer=animation.PillowWriter(fps=fps), dpi=dpi)
        out_path = gif
    plt.close(fig)
    print(f"  Campinho salvo: {out_path}")
    return out_path


# ════════════════════════════════════════════════════════════════════════════
# CAMINHO REAL — carrega tracking + pitch control (depende de gandula)
# ════════════════════════════════════════════════════════════════════════════
def load_real_soa(match_id, chain_id, player=None, cap=CAP_DEFAULT):
    """Carrega 1 SOA real e devolve o dict de render. Requer gandula + dados crus.

    Replica a janela/canonicalização/pitch-control do dei_runner_v2 para 1 chain.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dei_runner_v2 as R   # import tardio: puxa gandula só aqui

    import pandas as pd
    xt_grid = np.load(R.XT_GRID_FILE)
    chains  = pd.read_parquet(R.CHAINS_FILE)
    actions = pd.read_parquet(R.ACTIONS_FILE)

    soa = chains[(chains["match_id"] == match_id) & (chains["chain_id"] == chain_id)]
    if len(soa) == 0:
        raise ValueError(f"chain {chain_id} não encontrada no match {match_id}")
    soa = soa.iloc[0]
    period = int(soa["period"])

    trk, meta = R.load_tracking(match_id)
    dirs = R.build_dirs(trk, match_id, meta)
    rmap = R.roster_maps(match_id, meta)
    off = {1: float(meta["startPeriod1"]), 2: float(meta["startPeriod2"])}
    gx, gy = R.GRID
    xt_g = R.xt_on_grid(xt_grid, gx, gy)

    s, e = soa["start_time"] - off[period], soa["end_time"] - off[period]
    m = (trk["period"] == period) & (trk["elapsed_seconds"] >= s) & (trk["elapsed_seconds"] <= e)
    win = trk.loc[m]
    ufr = sorted(win["frame_id"].unique())
    keep = ufr[::R.STEP]
    win_ds = win[win["frame_id"].isin(keep)].copy()
    att = R.attack_side(soa["team_id"], meta)
    win_ds = R.canon(win_ds, dirs[(period, att)])

    res = R.pc_service().compute_window(win_ds, attacking_team=att)
    ppc = res.player_control
    if hasattr(ppc, "detach"):
        ppc = ppc.detach().cpu().numpy()
    na = len(res.attacking_player_ids)
    a_pc, d_pc = ppc[:na], ppc[na:]
    d_ids = list(res.defending_player_ids)

    f2s = win_ds.drop_duplicates("frame_id").set_index("frame_id")["elapsed_seconds"].to_dict()
    t_secs = np.array([f2s[f] for f in res.frame_ids], dtype=float)

    # escolhe o defensor: por nome/id, ou o de maior dei_cont acumulado
    side_of = {f"{side}:{shirt}": (side, rid, name, pos)
               for side in ("home", "away") for shirt, (rid, name, pos) in rmap[side].items()}
    j = _choose_defender(d_ids, side_of, a_pc, d_pc, xt_g, t_secs, player, cap)
    _, rid, cname, cpos = side_of.get(d_ids[j], ("?", "?", d_ids[j], "?"))

    frames = compute_frames(a_pc, d_pc, xt_g, t_secs, j, cap=cap)
    _attach_positions(frames, win_ds, res.frame_ids, att, d_ids, j)
    def_team = meta["awayTeam"]["name"] if att == "home" else meta["homeTeam"]["name"]
    frames.update(chosen_name=cname, chosen_pos=cpos, def_team=def_team, match_id=match_id,
                  chain_id=chain_id, period=period, off=off[period], events=[])
    return frames


def _choose_defender(d_ids, side_of, a_pc, d_pc, xt_g, t_secs, player, cap):
    if player is not None:
        for j, uid in enumerate(d_ids):
            _, rid, name, _ = side_of.get(uid, ("?", "?", "?", "?"))
            if str(player).lower() in str(name).lower() or str(player) == str(rid):
                return j
        raise ValueError(f"defensor {player!r} não está nessa SOA")
    best_j, best_v = 0, -np.inf
    for j in range(len(d_ids)):
        v = compute_frames(a_pc, d_pc, xt_g, t_secs, j, cap=cap)["running"]["dei_cont"][-1]
        if v > best_v:
            best_j, best_v = j, v
    return best_j


def _attach_positions(frames, win_ds, frame_ids, att, d_ids, j):
    """Preenche att_xy/def_xy/chosen_xy/ball_xy alinhados a frame_ids."""
    att_xy, def_xy, cho_xy, ball_xy = [], [], [], []
    chosen_uid = d_ids[j]
    by_frame = {f: g for f, g in win_ds.groupby("frame_id")}
    for f in frame_ids:
        g = by_frame.get(f)
        if g is None:
            att_xy.append(np.empty((0, 2))); def_xy.append(np.empty((0, 2)))
            cho_xy.append([np.nan, np.nan]); ball_xy.append([np.nan, np.nan]); continue
        a = g[g["team"] == att][["x", "y"]].values
        d = g[g["team"] != att][["x", "y"]].values
        att_xy.append(a); def_xy.append(d)
        cr = g[g["player_uid"] == chosen_uid][["x", "y"]].values
        cho_xy.append(cr[0] if len(cr) else [np.nan, np.nan])
        ball_xy.append(g[["ball_x", "ball_y"]].values[0])
    frames.update(att_xy=att_xy, def_xy=def_xy, chosen_xy=cho_xy, ball_xy=ball_xy)


# ════════════════════════════════════════════════════════════════════════════
# MODO SINTÉTICO — fabrica uma SOA p/ validar animação sem dados/gandula/ffmpeg
# ════════════════════════════════════════════════════════════════════════════
def build_synthetic(T=36, gx=GRID[0], gy=GRID[1], seed=7):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, L, gx); ys = np.linspace(0, W, gy)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")

    # xT cresce em direção ao gol (x grande)
    xt_g = (XX / L) ** 3 * 0.3 + 0.001

    def gauss(cx, cy, s=6.0):
        return np.exp(-(((XX - cx) ** 2 + (YY - cy) ** 2) / (2 * s ** 2)))

    # ataque avança; 1 defensor (j=0) fecha o espaço de ameaça perto do gol
    a_pc = np.zeros((3, T, gx, gy)); d_pc = np.zeros((2, T, gx, gy))
    att_xy, def_xy, cho_xy, ball_xy = [], [], [], []
    t_secs = np.linspace(0, 7.0, T)
    for t in range(T):
        f = t / (T - 1)
        ax1 = (60 + 40 * f, 34);  ax2 = (55 + 35 * f, 20);  ax3 = (50 + 30 * f, 50)
        dx1 = (78 + 20 * f, 34 + 2 * np.sin(6 * f))         # defensor escolhido cobre a zona
        dx2 = (88, 28)
        a_pc[0, t] = gauss(*ax1); a_pc[1, t] = gauss(*ax2); a_pc[2, t] = gauss(*ax3)
        d_pc[0, t] = gauss(*dx1, s=7.0) * 0.9; d_pc[1, t] = gauss(*dx2) * 0.7
        att_xy.append(np.array([ax1, ax2, ax3])); def_xy.append(np.array([dx1, dx2]))
        cho_xy.append(list(dx1)); ball_xy.append([60 + 40 * f, 34])

    # normaliza controle p/ [0,1) por célula (soma atq+def ≤ 1)
    tot = a_pc.sum(0) + d_pc.sum(0) + 1e-9
    a_pc /= tot[None]; d_pc /= tot[None]

    frames = compute_frames(a_pc, d_pc, xt_g, t_secs, j=0)
    frames.update(att_xy=att_xy, def_xy=def_xy, chosen_xy=cho_xy, ball_xy=ball_xy,
                  chosen_name="Zagueiro Sintético", chosen_pos="RCB", def_team="Demo FC",
                  match_id=0, chain_id=0, period=1, off=0.0,
                  events=[(t_secs[int(T * 0.7)] - t_secs[0], "passe")])
    return frames


# ════════════════════════════════════════════════════════════════════════════
# VÍDEO BROADCAST (HLS→MP4) — código fornecido, levemente integrado
# ════════════════════════════════════════════════════════════════════════════
import re
from urllib.request import Request, urlopen

_M3U8_RE = re.compile(r"""https?://[^\s'"]+?\.m3u8[^\s'"]*""", re.IGNORECASE)
_REJECT_PATTERNS = re.compile(
    r"audio[_-]?only|preview|ad[sx]?[_/]|preroll|midroll|postroll|bumper", re.IGNORECASE)
_MASTER_PATTERNS = re.compile(r"master|index|manifest|playlist", re.IGNORECASE)


def require_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg não encontrado no PATH. Instale (ex.: conda-forge ffmpeg).")


def _score_m3u8_url(url):
    score = 0
    if _REJECT_PATTERNS.search(url): score += 100
    if _MASTER_PATTERNS.search(url): score -= 10
    score -= min(len(url) // 30, 10)
    return score


def rank_m3u8_candidates(urls):
    return sorted(urls, key=_score_m3u8_url)


def resolve_hls_playlist_url(video_url, timeout_sec=15.0, validate=True):
    if not video_url:
        raise ValueError("video_url vazio")
    url = video_url.strip()
    if url.startswith("//"): url = "https:" + url
    if not url.startswith(("http://", "https://")): url = "https://" + url
    if ".m3u8" in url.lower(): return url
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=timeout_sec) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    cands = list(dict.fromkeys(_M3U8_RE.findall(html)))
    if not cands:
        raise RuntimeError(f"Nenhum .m3u8 no HTML de {url}")
    ranked = rank_m3u8_candidates(cands)
    if not validate:
        return ranked[0]
    for c in ranked:
        try:
            with urlopen(Request(c, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout_sec) as v:
                if "#EXTM3U" in v.read(4096).decode("utf-8", errors="ignore"):
                    return c
        except Exception:
            continue
    return ranked[0]


def clip_hls_to_mp4(playlist_url, start_sec, end_sec, out_path, reencode=True,
                    pad_sec=1.0, fast_seek=True):
    require_ffmpeg()
    start, end = float(start_sec), float(end_sec)
    if end <= start:
        raise ValueError(f"end_sec deve ser > start_sec ({start} -> {end})")
    pad = max(0.0, float(pad_sec))
    padded_start = max(0.0, start - pad)
    fine_start = start - padded_start
    fine_dur = end - start
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    wl = ["-protocol_whitelist", "file,http,https,tcp,tls,crypto"]
    pre = ["-ss", str(padded_start)] if fast_seek and padded_start > 0 else []
    venc = (["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac"]
            if reencode else ["-c", "copy"])
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *wl, *pre, "-i", playlist_url,
           "-ss", f"{fine_start:.6f}", "-t", f"{fine_dur:.6f}", *venc,
           "-movflags", "+faststart", "-avoid_negative_ts", "make_zero", "-y", str(out_path)]
    print("  ffmpeg:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Clipe vazio: {out_path}")
    return out_path


def side_by_side(left_mp4, right_mp4, out_path):
    """Junta broadcast (esq.) + campinho (dir.) lado a lado, mesma altura."""
    require_ffmpeg()
    out_path = Path(out_path)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(left_mp4), "-i", str(right_mp4),
           "-filter_complex",
           "[0:v]scale=-2:540[l];[1:v]scale=-2:540[r];[l][r]hstack=inputs=2",
           "-c:v", "libx264", "-crf", "20", "-y", str(out_path)]
    print("  ffmpeg hstack:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_path


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Renderiza uma SOA (campinho+DEI e/ou broadcast).")
    ap.add_argument("--match", type=int, help="match_id")
    ap.add_argument("--chain", type=int, help="chain_id da SOA")
    ap.add_argument("--player", type=str, default=None, help="nome/id do defensor (default: maior DEI)")
    ap.add_argument("--metric", choices=RUN_METRICS, default="dei_cont", help="métrica acumulada no overlay")
    ap.add_argument("--synthetic", action="store_true", help="usa SOA sintética (sem dados/gandula)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out-dir", type=str, default="results/render")
    ap.add_argument("--video", action="store_true", help="também clipa o broadcast (precisa --video-url)")
    ap.add_argument("--video-url", type=str, default=None, help="URL da página/m3u8 do jogo")
    ap.add_argument("--video-time-sec", type=float, default=None,
                    help="centro do clipe em segundos de VÍDEO (= metadata_df.video_time_milli/1000 "
                         "do frame do evento). NÃO é o period-clock.")
    ap.add_argument("--side-by-side", action="store_true", help="junta broadcast + campinho")
    args = ap.parse_args()

    outdir = Path(args.out_dir)
    if args.synthetic:
        data = build_synthetic()
        tag = "synthetic"
    else:
        if args.match is None or args.chain is None:
            ap.error("informe --match e --chain (ou use --synthetic)")
        data = load_real_soa(args.match, args.chain, player=args.player)
        tag = f"{args.match}_{args.chain}"

    campinho = animate_campinho(data, outdir / f"campinho_{tag}.mp4",
                                metric=args.metric, fps=args.fps)

    if args.video:
        if not args.video_url:
            ap.error("--video exige --video-url")
        if args.video_time_sec is None:
            ap.error("--video exige --video-time-sec (= video_time_milli/1000 do frame do evento)")
        playlist = resolve_hls_playlist_url(args.video_url.replace("\\", ""))
        center = args.video_time_sec
        broadcast = clip_hls_to_mp4(playlist, center - 3.0, center + 3.0,
                                    outdir / f"broadcast_{tag}.mp4", reencode=True)
        if args.side_by_side and str(campinho).endswith(".mp4"):
            sbs = side_by_side(broadcast, campinho, outdir / f"sidebyside_{tag}.mp4")
            print(f"  Side-by-side: {sbs}")
    print("Concluído.")


if __name__ == "__main__":
    main()

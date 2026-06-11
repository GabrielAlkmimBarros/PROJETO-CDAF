#!/usr/bin/env python3
"""build_xt_v2.py — xT grid 16×12 + tabelas de ações v2 com end_time por ação.

Execute a partir da raiz do projeto:
    python src/build_xt_v2.py

Mudanças em relação ao xt.ipynb (artefatos v1 não são sobrescritos):
  • XT_BINS = (16, 12)  → grid shape (12, 16) → data/processed/xt_grid_16x12.npy
  • end_time por ação extraído do JSON (END_TIME); fallback: start_time + DURATION;
    senão: start_time. Coluna nova em actions_v2.parquet / actions_OUT_v2.parquet.
"""
from pathlib import Path

import json
import numpy as np
import pandas as pd

# ── Caminhos ──────────────────────────────────────────────────────────────────
EVENTS_DIR    = Path("event_data/2024-2025")
PLAYERS_FILE  = EVENTS_DIR / "players.json"
PROCESSED_DIR = Path("data/processed")

# ── Parâmetros ────────────────────────────────────────────────────────────────
PITCH_LENGTH = 105.0
PITCH_WIDTH  = 68.0
XT_BINS      = (16, 12)   # (n_cols, n_rows) → grid shape (12, 16)
XT_TOL       = 1e-6
XT_MAX_ITERS = 200
KARUN_GOAL_OUTLIER_DISTANCE = 35.0
MIN_SHOTS_FOR_GOAL_PROB     = 5

ACTION_TYPE_MAP   = {"PA": "pass", "CR": "cross", "BC": "carry", "SH": "shot", "BREAK": "break"}
XT_ACTION_TYPES   = ["pass", "cross", "carry", "shot"]
BREAK_GAME_EVENT_TYPES          = {"1KO", "2KO"}
BREAK_GAME_EVENT_TYPES_WITH_OUT = {"1KO", "2KO", "OUT"}


# ── Helpers (idênticos ao xt.ipynb) ──────────────────────────────────────────
def _infer_home_attacks_positive(events: list) -> dict:
    sums = {1: [], 2: []}
    for e in events:
        ge = e.get("GAME_EVENTS") or {}
        period = ge.get("PERIOD")
        if period not in (1, 2):
            continue
        for p in (e.get("HOME_PLAYERS") or []):
            pos = p.get("POSITION") or ""
            if "CB" in pos and p.get("X") is not None:
                sums[period].append(p["X"])
    return {period: (np.mean(xs) < 0) if xs else True for period, xs in sums.items()}


def _executor_id(pe: dict, ge: dict, code: str):
    candidates = {
        "PA": ["PASSER_PLAYER_ID"],
        "CR": ["CROSSER_PLAYER_ID"],
        "BC": ["BALL_CARRIER_PLAYER_ID", "CARRIER_PLAYER_ID"],
        "SH": ["SHOOTER_PLAYER_ID"],
    }.get(code, [])
    for field in candidates:
        v = pe.get(field)
        if v is not None:
            return v
    return ge.get("PLAYER_ID")


def _action_success_and_goal(pe: dict, code: str):
    if code == "PA":
        return (pe.get("PASS_OUTCOME_TYPE") == "C", False)
    if code == "CR":
        return (pe.get("CROSS_OUTCOME_TYPE") == "C", False)
    if code == "BC":
        return (pe.get("BALL_CARRY_OUTCOME") in ("R", "L", "C"), False)
    if code == "SH":
        is_goal = pe.get("SHOT_OUTCOME_TYPE") == "G"
        return (is_goal, is_goal)
    return (False, False)


def _end_time(e: dict, start_time: float) -> float:
    """Extrai end_time do evento JSON. Fallback: start_time + DURATION; senão start_time."""
    et = e.get("END_TIME")
    if et is not None:
        return float(et)
    dur = e.get("DURATION")
    if dur is not None:
        return start_time + float(dur)
    return start_time


def load_raw_events(events_dir: Path, break_types: set) -> pd.DataFrame:
    """
    Carrega eventos Gradient v2.6 com end_time por ação.
    break_types determina quais GAME_EVENT_TYPEs geram markers BREAK.
    """
    rows = []
    paths = [p for p in sorted(events_dir.glob("*.json")) if p.stem.isdigit()]
    n_games = len(paths)

    for i, path in enumerate(paths):
        with open(path) as f:
            events = json.load(f)
        hap = _infer_home_attacks_positive(events)
        match_id = int(path.stem)

        for e in events:
            ge   = e.get("GAME_EVENTS")        or {}
            pe   = e.get("POSSESSION_EVENTS")  or {}
            ball = e.get("BALL")               or []

            period = ge.get("PERIOD")
            if period not in (1, 2):
                continue

            st = float(e.get("START_TIME") or 0.0)
            et = _end_time(e, st)

            if ge.get("GAME_EVENT_TYPE") in break_types:
                rows.append({
                    "match_id": match_id, "period": period,
                    "start_time": st, "end_time": et,
                    "home_ball": bool(ge.get("HOME_TEAM")) if ge.get("HOME_TEAM") is not None else False,
                    "action_code": "BREAK",
                    "team_id": ge.get("TEAM_ID"), "player_id": None,
                    "x": 0.0, "y": 0.0,
                    "success": False, "goal": False,
                    "setpiece_type": ge.get("SETPIECE_TYPE"),
                })
                continue

            code = pe.get("POSSESSION_EVENT_TYPE")
            if code not in ACTION_TYPE_MAP or code == "BREAK":
                continue
            home_ball = ge.get("HOME_TEAM")
            if home_ball is None:
                continue
            if not (ball and ball[0].get("X") is not None):
                continue

            home_pos = hap.get(period, True)
            attacker_positive = home_pos if home_ball else (not home_pos)
            x = ball[0]["X"] + PITCH_LENGTH / 2
            y = ball[0]["Y"] + PITCH_WIDTH  / 2
            if not attacker_positive:
                x = PITCH_LENGTH - x
                y = PITCH_WIDTH  - y

            success, goal = _action_success_and_goal(pe, code)
            rows.append({
                "match_id": match_id, "period": period,
                "start_time": st, "end_time": et,
                "home_ball": bool(home_ball),
                "action_code": code,
                "team_id": ge.get("TEAM_ID"),
                "player_id": _executor_id(pe, ge, code),
                "x": x, "y": y,
                "success": bool(success), "goal": bool(goal),
                "setpiece_type": ge.get("SETPIECE_TYPE"),
            })

        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{n_games} jogos lidos")

    print(f"Total: {n_games} jogos lidos")
    return pd.DataFrame(rows)


def load_player_names(players_file: Path) -> dict:
    players = json.loads(players_file.read_bytes())
    return {p["id"]: p.get("nickname") or f"{p.get('firstName','')} {p.get('lastName','')}".strip()
            for p in players}


def build_actions_table(raw_df: pd.DataFrame, player_names: dict) -> pd.DataFrame:
    """
    Constrói tabela de ações com end_time propagado do JSON de eventos.
    Idêntico ao xt.ipynb exceto pela coluna end_time adicional.
    """
    df = raw_df.sort_values(["match_id", "period", "start_time"]).reset_index(drop=True)

    is_action    = df["action_code"] != "BREAK"
    actions_only = df[is_action].copy()
    actions_only["x_end"] = actions_only.groupby("match_id")["x"].shift(-1)
    actions_only["y_end"] = actions_only.groupby("match_id")["y"].shift(-1)

    next_team   = actions_only.groupby("match_id")["team_id"].shift(-1)
    next_period = actions_only.groupby("match_id")["period"].shift(-1)
    is_successful_move = (
        actions_only["action_code"].isin(["PA", "CR", "BC"])
        & actions_only["success"]
    )
    boundary = is_successful_move & (
        (actions_only["team_id"] != next_team)
        | (actions_only["period"]  != next_period)
    )
    actions_only.loc[boundary, "x_end"] = np.nan
    actions_only.loc[boundary, "y_end"] = np.nan

    df["x_end"] = actions_only["x_end"].reindex(df.index)
    df["y_end"] = actions_only["y_end"].reindex(df.index)
    df.loc[~is_action, "x_end"] = 0.0
    df.loc[~is_action, "y_end"] = 0.0

    df["action_type"] = df["action_code"].map(ACTION_TYPE_MAP)
    df = df.dropna(subset=["x", "y", "x_end", "y_end"])
    df["player_name"] = df["player_id"].map(player_names).fillna("?")

    return df[[
        "match_id", "period", "start_time", "end_time", "action_type", "success",
        "team_id", "player_id", "player_name",
        "x", "y", "x_end", "y_end", "goal", "setpiece_type",
    ]].reset_index(drop=True)


def compute_xt(actions: pd.DataFrame, bins: tuple = XT_BINS,
               tol: float = XT_TOL, max_iters: int = XT_MAX_ITERS):
    """Karun Singh xT — idêntico ao xt.ipynb com bins parametrizável."""
    n_cols, n_rows = bins
    n_cells = n_cols * n_rows

    def pos_to_flat(x, y):
        col = np.clip((x / PITCH_LENGTH * n_cols).astype(int), 0, n_cols - 1)
        row = np.clip((y / PITCH_WIDTH  * n_rows).astype(int), 0, n_rows - 1)
        return row * n_cols + col

    df = actions[actions["action_type"].isin(XT_ACTION_TYPES)].copy()
    df["cell"]     = pos_to_flat(df["x"].values,     df["y"].values)
    df["cell_end"] = pos_to_flat(df["x_end"].values, df["y_end"].values)

    df["dist_to_goal"] = np.sqrt(
        (PITCH_LENGTH - df["x"]) ** 2 + (PITCH_WIDTH / 2 - df["y"]) ** 2
    )
    outlier_mask = (
        (df["action_type"] == "shot")
        & (df["goal"])
        & (df["dist_to_goal"] > KARUN_GOAL_OUTLIER_DISTANCE)
    )
    n_outliers = int(outlier_mask.sum())
    df = df.loc[~outlier_mask].copy()
    print(f"Gols outlier filtrados (>{KARUN_GOAL_OUTLIER_DISTANCE}m): {n_outliers}")

    total_count        = np.zeros(n_cells)
    shot_count         = np.zeros(n_cells)
    goal_count         = np.zeros(n_cells)
    move_success_count = np.zeros(n_cells)
    transition_count   = np.zeros((n_cells, n_cells))

    is_shot = df["action_type"].values == "shot"
    is_move = df["action_type"].isin(["pass", "cross", "carry"]).values
    succ    = df["success"].values
    goals   = df["goal"].values
    cells   = df["cell"].values
    cell_es = df["cell_end"].values

    for i in range(len(df)):
        c = cells[i]
        total_count[c] += 1
        if is_shot[i]:
            shot_count[c] += 1
            if goals[i]:
                goal_count[c] += 1
        elif is_move[i] and succ[i]:
            move_success_count[c] += 1
            transition_count[c, cell_es[i]] += 1

    shot_prob = np.divide(shot_count, total_count,
                          out=np.zeros_like(shot_count), where=total_count > 0)
    reliable  = shot_count >= MIN_SHOTS_FOR_GOAL_PROB
    goal_prob = np.divide(goal_count, shot_count,
                          out=np.zeros_like(goal_count), where=reliable)
    n_unreliable = int(((shot_count > 0) & ~reliable).sum())
    print(f"Células com chutes mas <{MIN_SHOTS_FOR_GOAL_PROB} (goal_prob zerado): {n_unreliable}")

    move_prob = np.divide(move_success_count, total_count,
                          out=np.zeros_like(move_success_count), where=total_count > 0)
    row_sums  = move_success_count.reshape(-1, 1)
    T = np.divide(transition_count, row_sums,
                  out=np.zeros_like(transition_count), where=row_sums > 0)

    xt = np.zeros(n_cells)
    for i in range(max_iters):
        xt_new = shot_prob * goal_prob + move_prob * (T @ xt)
        delta  = np.max(np.abs(xt_new - xt))
        xt     = xt_new
        if delta < tol:
            print(f"Convergiu em {i + 1} iterações (delta={delta:.2e})")
            break

    return xt.reshape(n_rows, n_cols)


def get_xt_value(xt_grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n_rows, n_cols = xt_grid.shape
    col = np.clip((x / PITCH_LENGTH * n_cols).astype(int), 0, n_cols - 1)
    row = np.clip((y / PITCH_WIDTH  * n_rows).astype(int), 0, n_rows - 1)
    return xt_grid[row, col]


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    player_names = load_player_names(PLAYERS_FILE)
    print(f"{len(player_names)} jogadores carregados")

    # ── Variante SEM OUT ──────────────────────────────────────────────────────
    print("\n=== Variante SEM OUT ===")
    raw_df = load_raw_events(EVENTS_DIR, BREAK_GAME_EVENT_TYPES)
    actions_df = build_actions_table(raw_df, player_names)
    n_breaks = int((actions_df["action_type"] == "break").sum())
    print(f"Linhas totais: {len(actions_df):,}  ações reais: {len(actions_df)-n_breaks:,}  BREAK: {n_breaks:,}")

    # xT 16×12
    print(f"\nComputando xT com XT_BINS={XT_BINS} ...")
    xt_grid = compute_xt(actions_df)
    print(f"xT shape={xt_grid.shape}  mín={xt_grid.min():.5f}  máx={xt_grid.max():.5f}")
    np.set_printoptions(precision=4, linewidth=150, suppress=True)
    print("xT grid (linha 0=fundo, col 15=gol adversário):")
    print(xt_grid)

    np.save(PROCESSED_DIR / "xt_grid_16x12.npy", xt_grid)
    print(f"\nSalvo: data/processed/xt_grid_16x12.npy  shape={xt_grid.shape}")

    # ΔxT
    move_mask = actions_df["action_type"].isin(["pass", "cross", "carry"]) & actions_df["success"]
    actions_df["xt_start"] = get_xt_value(xt_grid, actions_df["x"].values, actions_df["y"].values)
    actions_df["xt_end"]   = get_xt_value(xt_grid, actions_df["x_end"].values, actions_df["y_end"].values)
    actions_df["delta_xt"] = np.where(move_mask, actions_df["xt_end"] - actions_df["xt_start"], np.nan)

    actions_df.to_parquet(PROCESSED_DIR / "actions_v2.parquet", index=False, engine="fastparquet")
    print(f"Salvo: data/processed/actions_v2.parquet  ({len(actions_df):,} linhas)")

    # ── Variante COM OUT ──────────────────────────────────────────────────────
    print("\n=== Variante COM OUT ===")
    raw_df_out    = load_raw_events(EVENTS_DIR, BREAK_GAME_EVENT_TYPES_WITH_OUT)
    actions_df_out = build_actions_table(raw_df_out, player_names)

    move_mask_out = actions_df_out["action_type"].isin(["pass", "cross", "carry"]) & actions_df_out["success"]
    actions_df_out["xt_start"] = get_xt_value(xt_grid, actions_df_out["x"].values, actions_df_out["y"].values)
    actions_df_out["xt_end"]   = get_xt_value(xt_grid, actions_df_out["x_end"].values, actions_df_out["y_end"].values)
    actions_df_out["delta_xt"] = np.where(move_mask_out,
                                          actions_df_out["xt_end"] - actions_df_out["xt_start"], np.nan)

    actions_df_out.to_parquet(PROCESSED_DIR / "actions_OUT_v2.parquet", index=False, engine="fastparquet")
    n_breaks_out = int((actions_df_out["action_type"] == "break").sum())
    print(f"Linhas totais: {len(actions_df_out):,}  ações reais: {len(actions_df_out)-n_breaks_out:,}  BREAK: {n_breaks_out:,}")
    print(f"Salvo: data/processed/actions_OUT_v2.parquet  ({len(actions_df_out):,} linhas)")

    # ── Diagnóstico: end_time ─────────────────────────────────────────────────
    real = actions_df[actions_df["action_type"] != "break"]
    n_et_gt_st = int((real["end_time"] > real["start_time"]).sum())
    pct = 100 * n_et_gt_st / len(real)
    print(f"\n=== Diagnóstico end_time ===")
    print(f"Ações com end_time > start_time: {n_et_gt_st:,} / {len(real):,}  ({pct:.1f}%)")
    dur = real["end_time"] - real["start_time"]
    print(f"Duração por ação (end_time - start_time):")
    print(dur.describe().round(3).to_string())

    print("\nConcluído.")


if __name__ == "__main__":
    main()

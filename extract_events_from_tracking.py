"""
Extrai eventos do arquivo .jsonl.bz2 de tracking e converte para o
formato Gradient v2.6 (GradientEventRow) esperado pelo notebook da aula 6.

Cada evento único (game_event_id + possession_event_id) vira uma linha no JSON,
com as posições dos jogadores do primeiro frame em que o evento aparece.
"""

import bz2
import json
import sys
from pathlib import Path


def build_jersey_to_player_id(roster_path, home_team_id, away_team_id):
    roster = json.loads(Path(roster_path).read_bytes())
    home_map = {}
    away_map = {}
    for entry in roster:
        team_id = str(entry['team']['id'])
        jersey = str(entry['shirtNumber'])
        player_id = int(entry['player']['id'])
        if team_id == str(home_team_id):
            home_map[jersey] = player_id
        elif team_id == str(away_team_id):
            away_map[jersey] = player_id
    return home_map, away_map


def convert_players(pff_players, jersey_to_id):
    result = []
    for p in pff_players:
        jersey = str(p.get('jerseyNum', ''))
        player_id = jersey_to_id.get(jersey)
        if player_id is None:
            continue
        result.append({
            'PLAYER_ID': player_id,
            'JERSEY_NUM': int(jersey),
            'X': p['x'],
            'Y': p['y'],
            'SPEED': p.get('speed'),
            'CONFIDENCE': p.get('confidence'),
            'VISIBILITY': p.get('visibility'),
        })
    return result


def convert_ball(pff_balls):
    if not pff_balls:
        return None
    b = pff_balls[0]
    return {
        'X': b.get('x'),
        'Y': b.get('y'),
        'Z': b.get('z'),
        'VISIBILITY': b.get('visibility'),
    }


def extract_events(match_id, data_dir='data/raw'):
    data_dir = Path(data_dir) / str(match_id)
    bz2_path = data_dir / f'{match_id}.jsonl.bz2'
    meta = json.loads((data_dir / 'metadata.json').read_bytes())

    home_team_id = str(meta['homeTeam']['id'])
    away_team_id = str(meta['awayTeam']['id'])
    competition_name = meta.get('competition', {}).get('name', 'Premier League')
    season = '2024-2025'

    home_map, away_map = build_jersey_to_player_id(
        data_dir / 'rosters.json', home_team_id, away_team_id
    )

    seen = set()
    rows = []

    with bz2.open(bz2_path, 'rb') as f:
        for raw_line in f:
            frame = json.loads(raw_line)

            ge = frame.get('game_event')
            pe = frame.get('possession_event')
            if not ge:
                continue

            key = (frame.get('game_event_id'), frame.get('possession_event_id'))
            if key in seen:
                continue
            seen.add(key)

            home_players = convert_players(
                frame.get('homePlayers') or [], home_map
            )
            away_players = convert_players(
                frame.get('awayPlayers') or [], away_map
            )
            ball = convert_ball(frame.get('balls') or [])

            row = {
                'GAME_ID': int(ge['game_id']),
                'COMPETITION_ID': 0,
                'COMPETITION_NAME': competition_name,
                'SEASON': season,
                'GAME_EVENT_ID': int(frame.get('game_event_id', 0)),
                'POSSESSION_EVENT_ID': frame.get('possession_event_id'),
                'START_TIME': ge.get('start_time', 0.0),
                'END_TIME': ge.get('end_time'),
                'DURATION': ge.get('duration', 0.0),
                'EVENT_TIME': ge.get('start_time', 0.0),
                'SEQUENCE': ge.get('sequence'),
                'VIDEO_URL': ge.get('video_url', ''),
                'FRAME_NUM': int(frame.get('frameNum', 0)),
                'UPDATED_AT': 0,
                'GAME_EVENTS': ge,
                'POSSESSION_EVENTS': pe,
                'FOULS': None,
                'GRADES': None,
                'STADIUM_METADATA': None,
                'HOME_PLAYERS': home_players,
                'AWAY_PLAYERS': away_players,
                'BALL': [ball] if ball else [],
            }
            rows.append(row)

    return rows


def main():
    match_id = int(sys.argv[1]) if len(sys.argv) > 1 else 32370
    out_dir = Path('data/events/premier-league/2024-2025')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{match_id}.json'

    print(f'Extraindo eventos do match {match_id}...')
    rows = extract_events(match_id)
    print(f'  {len(rows)} eventos unicos extraidos.')

    out_path.write_bytes(json.dumps(rows, ensure_ascii=False).encode())
    print(f'  Salvo em: {out_path}')


if __name__ == '__main__':
    main()

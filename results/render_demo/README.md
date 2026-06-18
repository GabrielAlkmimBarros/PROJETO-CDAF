# Render de SOA — comprovação visual do DEI

Ferramenta para renderizar **uma SOA** e mostrar o DEI "trabalhando": campinho
animado com a superfície de ameaça + o valor de DEI do defensor correndo quadro a
quadro, e (opcional) o clipe de broadcast da mesma jogada, lado a lado.

Script: [`src/render_soa.py`](../../src/render_soa.py).

---

## Arquitetura (por que roda em duas máquinas)

| Parte | Depende de | Onde roda |
|---|---|---|
| Matemática das superfícies (`compute_frames`) | só numpy | qualquer lugar |
| Animação do campinho (`animate_campinho`) | matplotlib (+ffmpeg p/ mp4) | qualquer lugar |
| Carregamento real (`load_real_soa`) | **gandula + dados crus** | máquina de dados |
| Clipe de broadcast (`clip_hls_to_mp4`) | **ffmpeg + servidor de vídeo** | máquina de dados |

A matemática espelha fielmente o `dei_runner_v2.py` (linhas 285–338): `pcxt = xt_g·S_a`
(ameaça), `ctrl_t` (controle do defensor sobre a zona de ameaça) e o DEI por frame.

O modo `--synthetic` fabrica uma SOA plausível e exercita animação + escrita **sem**
gandula/ffmpeg/dados — foi como a lógica foi validada (gerou `campinho_synthetic.gif`).

---

## Pré-requisitos (máquina de dados)

- `gandula` instalado.
- `ffmpeg` no PATH (para `.mp4` e para o broadcast/side-by-side).
- Inputs do runner presentes:
  - `data/dados_drive/<match>/` (tracking + `metadata.json` + `rosters.json`)
  - `data/processed/xt_grid_16x12.npy`
  - `data/processed/chains_OUT_v2.parquet`
  - `data/processed/actions_v2.parquet`

> Sem `ffmpeg`, a animação cai para **GIF** (writer `pillow`) automaticamente.

---

## Uso

### 1) Só o campinho com overlay DEI
```bash
python src/render_soa.py --match 32208 --chain 62758 --metric dei_cont
```
Saída: `results/render/campinho_32208_62758.mp4`.
Sem `--player`, escolhe o defensor de **maior DEI** da jogada; ou `--player "Branthwaite"`.

### 2) Campinho + broadcast + lado a lado
```bash
python src/render_soa.py --match 32208 --chain 62758 --metric dei_cont \
  --video --side-by-side \
  --video-url "<match_metadata['videos']['videoUrl'] já com o replace do staging>" \
  --video-time-sec <metadata_df[metadata_df.frame_id==PASS_FRAME].video_time_milli / 1000>
```
Saídas: `broadcast_*.mp4`, `sidebyside_*.mp4`.

### 3) Validação (qualquer máquina, sem dados)
```bash
python src/render_soa.py --synthetic --out-dir results/render_demo
```

---

## Argumentos

| Flag | Descrição |
|---|---|
| `--match` / `--chain` | identificam a SOA (obrigatórios fora do `--synthetic`) |
| `--player` | nome (substring) ou id do defensor; default = maior DEI da jogada |
| `--metric` | `dei_cont` (default), `dei_supr_g2` ou `dei_zone` — métrica de fluxo acumulada no overlay |
| `--synthetic` | SOA fabricada, sem gandula/dados |
| `--fps` | quadros/seg da animação (default 10) |
| `--out-dir` | pasta de saída (default `results/render`) |
| `--video` | também clipa o broadcast (exige `--video-url` e `--video-time-sec`) |
| `--video-url` | URL da página ou `.m3u8` do jogo |
| `--video-time-sec` | centro do clipe em segundos de **VÍDEO** (`video_time_milli/1000` do frame do evento) — **não** é period-clock |
| `--side-by-side` | junta broadcast (esq.) + campinho (dir.) via `ffmpeg hstack` |

---

## Casar métrica ↔ jogada (importante)

O overlay correndo usa uma métrica de **fluxo** (acumula por frame). Para o demo
"bater", escolha a SOA pelo mesmo eixo que vai mostrar:

| Overlay | SOA sugerida | Obs |
|---|---|---|
| `dei_cont` | Branthwaite — match **32208**, chain **62758** (42s) | top zagueiro em dei_cont |
| `dei_supr_g2` | Milenković — **32075** / **23499** (72s) | Burgess (32077/24270) é maior, mas 94s |
| `dei_disc_v2` (por evento) | Nathan Collins — **32047** / **15265** (14s) | é por-evento; overlay mostra um fluxo + marcador do evento |

(SOAs obtidas filtrando `results/dei_per_soa/*.parquet` pelos zagueiros de maior DEI.)

---

## Ressalvas

- **O caminho real ainda não foi testado com dados** (neste repo não há gandula/tracking).
  Ele espelha a janela/canonicalização/pitch-control do `dei_runner_v2`; valide no
  primeiro run, em especial o casamento `player_uid` → defensor escolhido.
- `--video-time-sec` é tempo de **vídeo**; `PASS_FRAME` é o frame do evento-chave que
  você quer centralizar (mesma origem do snippet original).
- O clipe usa `reencode=True` (cortes precisos). Se ficar lento, troque para `copy`.
- `campinho_synthetic.gif` nesta pasta é só artefato de validação.

"""
FastAPI server that lets a browser play generals.io against the trained model.

Each browser session owns one GameState. A background task ticks every
TICK_SECONDS: pops a queued human move, asks the model for its move, applies
both, updates fog, and stores the result. The browser polls /state.

Pulls the game simulator + model from the sibling ``generals-model`` repo.
"""

import asyncio
import json
import os
import random
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO = Path(os.environ.get(
    "GENERALS_MODEL_DIR",
    Path(__file__).resolve().parent.parent / "generals-model",
)).resolve()
sys.path.insert(0, str(REPO))

# Pure-Python modules (no pygame):
from replay_to_tensor import (  # noqa: E402
    MAX_H, MAX_W,
    TERRAIN_CITY, TERRAIN_KING, TERRAIN_MOUNTAIN, TERRAIN_UNKNOWN_OBSTACLE,
    apply_move, apply_troop_generation, init_game_state, parse_replay,
    state_to_tensor,
)
from model import ConvResNet, FeedForwardNet  # noqa: E402

HUMAN = 1
MODEL = 2
DIR_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
TICK_SECONDS = float(os.environ.get("TICK_SECONDS", "0.5"))
IDLE_TIMEOUT = 600  # drop sessions idle for 10 minutes
# HF Spaces pause a free Space after ~48h with no HTTP traffic; the next
# request then pays a cold-start rebuild. We self-ping the Space's own public
# URL on this interval so the idle timer never fires while the container runs.
KEEPALIVE_SECONDS = float(os.environ.get("KEEPALIVE_SECONDS", "300"))


# ── Game helpers (inlined from play.py to avoid the pygame dep) ──────────────

def _build_model(arch: str):
    if arch == "conv":
        return ConvResNet(hidden=128, num_blocks=10)
    if arch == "ffn":
        return FeedForwardNet()
    raise ValueError(f"unknown arch: {arch}")


def load_model(checkpoint_path: str, arch: str, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        arch = ckpt.get("arch", arch)
        state_dict = ckpt.get("model_state_dict", ckpt)
    else:
        state_dict = ckpt
    m = _build_model(arch).to(device)
    m.load_state_dict(state_dict)
    m.eval()
    return m, arch


def fresh_state(replay_path: str):
    replay = parse_replay(replay_path)
    if len(replay["usernames"]) != 2:
        raise ValueError(f"{replay_path} is not a 2-player replay")
    return init_game_state(replay), replay


def find_human_king(state):
    locs = np.argwhere((state.terrain == TERRAIN_KING) & (state.ownership == HUMAN))
    if len(locs) == 0:
        return None
    r, c = locs[0]
    return int(r), int(c)


def valid_human_move(state, sr, sc, direction, is50):
    if sr is None or direction is None:
        return None
    if not (0 <= sr < state.map_height and 0 <= sc < state.map_width):
        return None
    if state.ownership[sr, sc] != HUMAN:
        return None
    dr, dc = DIR_DELTAS[direction]
    er, ec = sr + dr, sc + dc
    if not (0 <= er < state.map_height and 0 <= ec < state.map_width):
        return None
    if state.terrain[er, ec] == TERRAIN_MOUNTAIN:
        return None
    troops = int(state.troop_count[sr, sc])
    moving = troops // 2 if is50 else troops - 1
    if moving < 1:
        return None
    return (sr * state.map_width + sc, er * state.map_width + ec, is50)


def _decode_flat(class_index):
    channel = class_index // 1024
    rem = class_index % 1024
    row, col = rem // 32, rem % 32
    return row, col, channel // 2, channel % 2


def select_model_move(model, state, device, topk=200):
    inp = state_to_tensor(state, MODEL)
    tensor = torch.tensor(inp).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
    top_idx = torch.topk(logits, k=min(topk, logits.shape[1]), dim=1).indices[0].tolist()
    for class_index in top_idx:
        row, col, direction, split = _decode_flat(class_index)
        if not (0 <= row < state.map_height and 0 <= col < state.map_width):
            continue
        if state.ownership[row, col] != MODEL:
            continue
        troops = int(state.troop_count[row, col])
        moving = troops // 2 if split else troops - 1
        if moving < 1:
            continue
        dr, dc = DIR_DELTAS[direction]
        er, ec = row + dr, col + dc
        if not (0 <= er < state.map_height and 0 <= ec < state.map_width):
            continue
        if state.terrain[er, ec] == TERRAIN_MOUNTAIN:
            continue
        return (row * state.map_width + col, er * state.map_width + ec, bool(split))
    return None


def apply_moves_and_tick(state, human_move, model_move):
    state.turn += 1
    apply_troop_generation(state)
    if human_move is not None:
        apply_move(state, human_move[0], human_move[1], human_move[2])
    if model_move is not None:
        apply_move(state, model_move[0], model_move[1], model_move[2])
    state._update_all_vision()


def game_result(state):
    human_kings = ((state.terrain == TERRAIN_KING) & (state.ownership == HUMAN)).any()
    model_kings = ((state.terrain == TERRAIN_KING) & (state.ownership == MODEL)).any()
    if not human_kings:
        return "loss"
    if not model_kings:
        return "win"
    return None


def pick_replay() -> str:
    for d in ("data-val", "data-test"):
        full = REPO / d
        if not full.is_dir():
            continue
        files = [p for p in full.iterdir() if p.suffix == ".gioreplay"]
        random.shuffle(files)
        for f in files[:50]:
            try:
                with open(f) as fp:
                    rep = json.load(fp)
                if len(rep.get("usernames", [])) == 2:
                    return str(f)
            except Exception:
                continue
    raise RuntimeError(f"no 2-player .gioreplay files found under {REPO}")


# ── Session + HTTP layer ─────────────────────────────────────────────────────

class Session:
    def __init__(self, state, replay_path):
        self.state = state
        self.replay_path = replay_path
        self.queue = deque()
        self.cursor = find_human_king(state)
        self.last_human_move = None
        self.last_model_move = None
        self.result: Optional[str] = None
        self.last_access = time.monotonic()
        # One no-fog snapshot per turn, for the post-game replay. index 0 is
        # the starting board (before any ticks).
        self.snapshots: list[dict] = [_snapshot(state, None, None)]
        # Set by _tick whenever a new state is ready, so SSE subscribers can
        # push it to the browser instead of being polled.
        self.updated = asyncio.Event()


sessions: dict[str, Session] = {}
MODEL_OBJ = None
DEVICE = None


def _resolve_checkpoint() -> str:
    env = os.environ.get("CHECKPOINT")
    if env and os.path.isfile(env):
        return env
    ckpt_dir = REPO / "model-checkpoint"
    if ckpt_dir.is_dir():
        files = sorted(ckpt_dir.glob("*.pt"))
        if files:
            return str(files[0])
    files = sorted(REPO.glob("*.pt"))
    if files:
        return str(files[0])
    raise RuntimeError(f"no .pt checkpoint found under {REPO}")


app = FastAPI()


@app.on_event("startup")
async def _startup():
    global MODEL_OBJ, DEVICE
    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    ckpt = _resolve_checkpoint()
    MODEL_OBJ, arch = load_model(ckpt, "conv", DEVICE)
    print(f"[generals-server] loaded {arch} from {ckpt} on {DEVICE}", flush=True)
    asyncio.create_task(_tick_loop())
    asyncio.create_task(_keepalive_loop())


async def _keepalive_loop():
    """Ping our own public URL on an interval so HF's idle timer never fires.

    HF injects the Space's external hostname as ``SPACE_HOST`` (e.g.
    ``jinglinli-generals-io-demo.hf.space``). Hitting it over the public URL
    counts as real traffic and resets the ~48h inactivity clock, so a running
    container stays warm and browsers never hit a cold-start rebuild.
    """
    host = os.environ.get("SPACE_HOST")
    if not host:
        print("[keepalive] SPACE_HOST unset; self-ping disabled", flush=True)
        return
    url = f"https://{host}/healthz"
    print(f"[keepalive] pinging {url} every {KEEPALIVE_SECONDS:.0f}s", flush=True)
    async with httpx.AsyncClient(timeout=10) as client:
        while True:
            await asyncio.sleep(KEEPALIVE_SECONDS)
            try:
                r = await client.get(url)
                print(f"[keepalive] {r.status_code}", flush=True)
            except Exception as e:
                print(f"[keepalive] ping failed: {e}", flush=True)


async def _tick_loop():
    while True:
        await asyncio.sleep(TICK_SECONDS)
        now = time.monotonic()
        for sid in list(sessions.keys()):
            sess = sessions.get(sid)
            if sess is None:
                continue
            if now - sess.last_access > IDLE_TIMEOUT:
                sessions.pop(sid, None)
                continue
            if sess.result is not None:
                continue
            try:
                _tick(sess)
            except Exception as e:
                print(f"[tick error] {sid}: {e}", flush=True)


def _tick(sess: Session) -> None:
    state = sess.state
    human_move = None
    if sess.queue:
        src, direction, is50 = sess.queue.popleft()
        human_move = valid_human_move(state, src[0], src[1], direction, is50)
    model_move = select_model_move(MODEL_OBJ, state, DEVICE)
    apply_moves_and_tick(state, human_move, model_move)
    sess.last_human_move = human_move
    sess.last_model_move = model_move
    sess.result = game_result(state)
    sess.snapshots.append(_snapshot(state, human_move, model_move))
    sess.updated.set()  # wake any SSE subscriber for this session


def _pov_payload(sess: Session) -> dict:
    state = sess.state
    h, w = state.map_height, state.map_width
    fog = state._get_fog(HUMAN)
    discovered = state.discovered[HUMAN]

    terrain_view = state.terrain.copy()
    ownership = state.ownership.copy().astype(np.int32)
    troops = state.troop_count.copy().astype(np.int32)

    ownership[fog] = 0
    troops[fog] = 0

    obstacle_mask = (terrain_view == TERRAIN_MOUNTAIN) | (terrain_view == TERRAIN_CITY)
    terrain_view[obstacle_mask & fog] = TERRAIN_UNKNOWN_OBSTACLE

    tiles, total_troops = state.compute_global_stats()

    return {
        "turn": int(state.turn),
        "map_width": int(w),
        "map_height": int(h),
        "terrain": terrain_view.astype(int).flatten().tolist(),
        "ownership": ownership.flatten().tolist(),
        "troops": troops.flatten().tolist(),
        "fog": fog.astype(int).flatten().tolist(),
        "discovered": discovered.astype(int).flatten().tolist(),
        "cursor": list(sess.cursor) if sess.cursor is not None else None,
        "queue": [[list(src), d, bool(is50)] for (src, d, is50) in sess.queue],
        "last_human_move": _move_to_json(sess.last_human_move),
        "last_model_move": _move_to_json(sess.last_model_move),
        "result": sess.result,
        "stats": {
            "you":   {"army": int(total_troops[HUMAN - 1]), "land": int(tiles[HUMAN - 1])},
            "model": {"army": int(total_troops[MODEL - 1]), "land": int(tiles[MODEL - 1])},
        },
    }


def _move_to_json(m):
    if m is None:
        return None
    return {"start": int(m[0]), "end": int(m[1]), "is50": bool(m[2])}


def _snapshot(state, human_move, model_move) -> dict:
    """Full no-fog snapshot, used for post-game replay."""
    tiles, total_troops = state.compute_global_stats()
    return {
        "turn": int(state.turn),
        "map_width": int(state.map_width),
        "map_height": int(state.map_height),
        "terrain": state.terrain.astype(int).flatten().tolist(),
        "ownership": state.ownership.astype(int).flatten().tolist(),
        "troops": state.troop_count.astype(int).flatten().tolist(),
        "last_human_move": _move_to_json(human_move),
        "last_model_move": _move_to_json(model_move),
        "stats": {
            "you":   {"army": int(total_troops[HUMAN - 1]), "land": int(tiles[HUMAN - 1])},
            "model": {"army": int(total_troops[MODEL - 1]), "land": int(tiles[MODEL - 1])},
        },
    }


@app.post("/new")
async def new_game():
    replay_path = pick_replay()
    state, _ = fresh_state(replay_path)
    sid = uuid.uuid4().hex
    sessions[sid] = Session(state, replay_path)
    return {"session_id": sid, "state": _pov_payload(sessions[sid])}


@app.get("/replay/{sid}")
async def get_replay(sid: str):
    sess = sessions.get(sid)
    if sess is None:
        raise HTTPException(404, "session not found")
    sess.last_access = time.monotonic()
    return {"result": sess.result, "snapshots": sess.snapshots}


@app.get("/state/{sid}")
async def get_state(sid: str):
    sess = sessions.get(sid)
    if sess is None:
        raise HTTPException(404, "session not found")
    sess.last_access = time.monotonic()
    return _pov_payload(sess)


@app.get("/events/{sid}")
async def events(sid: str):
    """Server-Sent Events stream: pushes a fresh state on every tick, so the
    browser never has to poll. A periodic comment keeps proxies from closing
    the idle connection between ticks."""
    if sessions.get(sid) is None:
        raise HTTPException(404, "session not found")

    async def gen():
        sess = sessions.get(sid)
        sess.last_access = time.monotonic()
        yield f"data: {json.dumps(_pov_payload(sess))}\n\n"  # initial frame
        while True:
            sess = sessions.get(sid)
            if sess is None:
                break
            try:
                await asyncio.wait_for(sess.updated.wait(), timeout=15)
                sess.updated.clear()
            except asyncio.TimeoutError:
                sess.last_access = time.monotonic()
                yield ": ping\n\n"  # heartbeat
                continue
            sess.last_access = time.monotonic()
            yield f"data: {json.dumps(_pov_payload(sess))}\n\n"
            if sess.result is not None:
                break  # game over; client closes the stream and enters replay

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class MoveIn(BaseModel):
    direction: int  # 0=up 1=down 2=left 3=right
    split: bool = False


@app.post("/move/{sid}")
async def queue_move(sid: str, move: MoveIn):
    sess = sessions.get(sid)
    if sess is None:
        raise HTTPException(404, "session not found")
    sess.last_access = time.monotonic()
    if sess.cursor is None or move.direction not in (0, 1, 2, 3):
        return {"ok": False}
    dr, dc = DIR_DELTAS[move.direction]
    nr, nc = sess.cursor[0] + dr, sess.cursor[1] + dc
    if not (0 <= nr < sess.state.map_height and 0 <= nc < sess.state.map_width):
        return {"ok": False}
    sess.queue.append((sess.cursor, move.direction, move.split))
    sess.cursor = (nr, nc)
    return {"ok": True, "cursor": list(sess.cursor), "queue_len": len(sess.queue)}


class CursorIn(BaseModel):
    r: int
    c: int


@app.post("/cursor/{sid}")
async def set_cursor(sid: str, body: CursorIn):
    sess = sessions.get(sid)
    if sess is None:
        raise HTTPException(404, "session not found")
    sess.last_access = time.monotonic()
    if 0 <= body.r < sess.state.map_height and 0 <= body.c < sess.state.map_width:
        sess.cursor = (body.r, body.c)
    return {"cursor": list(sess.cursor) if sess.cursor else None}


@app.post("/clear_queue/{sid}")
async def clear_queue(sid: str):
    sess = sessions.get(sid)
    if sess is None:
        raise HTTPException(404, "session not found")
    sess.last_access = time.monotonic()
    sess.queue.clear()
    return {"ok": True}


@app.post("/pop_queue/{sid}")
async def pop_queue(sid: str):
    sess = sessions.get(sid)
    if sess is None:
        raise HTTPException(404, "session not found")
    sess.last_access = time.monotonic()
    if sess.queue:
        sess.queue.pop()
    return {"ok": True, "queue_len": len(sess.queue)}


@app.get("/healthz")
async def healthz():
    """Cheap liveness probe. Target of the self-ping keep-alive loop."""
    return {"ok": True, "sessions": len(sessions)}


STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

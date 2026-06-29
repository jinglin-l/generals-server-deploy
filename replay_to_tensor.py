"""
Converts a .gioreplay JSON file into training tensors.

Pipeline:
  1. Parse the replay JSON
  2. Simulate the game turn-by-turn, reconstructing board state
  3. At each move, tensorize the board from the acting player's perspective
  4. Pair with the action they took (training label)

Tensor layout (input):
  Layer 0: terrain      — 0=padding, 1=empty, 2=mountain, 3=city, 4=king_tower
  Layer 1: ownership    — 0=no one, 1=me, 2-8=opponents
  Layer 2: troop_count  — integer
  Layer 3: fog          — 0/1
  Layer 4: discovered   — 0/1 (have I ever seen this square?)
  Flat:    turn_number  — scalar (current turn)
  Flat:    global_stats — 2*p values (tiles_owned + total_troops per player)

  input_size = (5 * 32 * 32) + 1 + (2 * 8) = 5,137

Tensor layout (output / action label):
  square_select: index into 32*32 = 1,024 (which square to move from)
  split:         0 or 1
  direction:     0=up, 1=down, 2=left, 3=right
"""

import json
import numpy as np
import torch
from dataclasses import dataclass, field

MAX_H = 32
MAX_W = 32
MAX_PLAYERS = 8

# Terrain enum
TERRAIN_PADDING = 0
TERRAIN_UNKNOWN_OBSTACLE = 1
TERRAIN_EMPTY = 2
TERRAIN_MOUNTAIN = 3
TERRAIN_CITY = 4
TERRAIN_KING = 5

# Direction enum
DIR_UP = 0
DIR_DOWN = 1
DIR_LEFT = 2
DIR_RIGHT = 3


def direction_from_move(start, end, map_width):
    """Determine direction from start cell index to end cell index."""
    diff = end - start
    if diff == -map_width:
        return DIR_UP
    elif diff == map_width:
        return DIR_DOWN
    elif diff == -1:
        return DIR_LEFT
    elif diff == 1:
        return DIR_RIGHT
    else:
        raise ValueError(f"Invalid move: {start} -> {end} (diff={diff}, width={map_width})")


@dataclass
class GameState:
    """Full board state at a point in time."""
    map_width: int
    map_height: int
    num_players: int

    # H x W arrays (using actual map dimensions, not padded)
    terrain: np.ndarray    # terrain enum values
    ownership: np.ndarray  # 0=none, 1..num_players = player (1-indexed)
    troop_count: np.ndarray

    # Per-player fog/discovery tracking: player_index -> H x W bool array
    discovered: dict = field(default_factory=dict)

    # Current turn (as displayed in game)
    turn: int = 0

    def init_discovery(self):
        """Initialize discovery maps for each player based on their starting vision."""
        for p in range(1, self.num_players + 1):
            self.discovered[p] = np.zeros((self.map_height, self.map_width), dtype=bool)
        self._update_all_vision()

    def _get_fog(self, player):
        """Compute fog of war for a player. Fog=False for cells adjacent to owned cells."""
        owned = (self.ownership == player)
        visible = np.zeros_like(owned)
        # A cell is visible if it's owned or adjacent (8-directional) to an owned cell
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                shifted = np.roll(np.roll(owned, dr, axis=0), dc, axis=1)
                # Zero out wrapped edges
                if dr == -1:
                    shifted[-1, :] = False
                elif dr == 1:
                    shifted[0, :] = False
                if dc == -1:
                    shifted[:, -1] = False
                elif dc == 1:
                    shifted[:, 0] = False
                visible |= shifted
        return ~visible  # fog = not visible

    def _update_all_vision(self):
        """Update discovered maps for all players based on current visibility."""
        for p in range(1, self.num_players + 1):
            fog = self._get_fog(p)
            # Everything currently not fogged is now discovered
            self.discovered[p] |= ~fog

    def compute_global_stats(self):
        """Return (tiles_owned, total_troops) for each player slot 1..MAX_PLAYERS."""
        tiles = np.zeros(MAX_PLAYERS, dtype=np.int32)
        troops = np.zeros(MAX_PLAYERS, dtype=np.int32)
        for p in range(1, self.num_players + 1):
            mask = (self.ownership == p)
            tiles[p - 1] = mask.sum()
            troops[p - 1] = self.troop_count[mask].sum()
        return tiles, troops


def parse_replay(filepath):
    """Parse a .gioreplay file and return the replay dict."""
    with open(filepath, 'r') as f:
        return json.load(f)


def init_game_state(replay):
    """Build the initial board state from replay data."""
    w = replay['mapWidth']
    h = replay['mapHeight']
    num_players = len(replay['usernames'])

    terrain = np.full((h, w), TERRAIN_EMPTY, dtype=np.int32)
    ownership = np.zeros((h, w), dtype=np.int32)
    troop_count = np.zeros((h, w), dtype=np.int32)

    # Place mountains
    for idx in replay['mountains']:
        r, c = divmod(idx, w)
        terrain[r, c] = TERRAIN_MOUNTAIN

    # Place cities with their initial armies
    for idx, armies in zip(replay['cities'], replay['cityArmies']):
        r, c = divmod(idx, w)
        terrain[r, c] = TERRAIN_CITY
        troop_count[r, c] = armies

    # Place generals (king towers) — each player starts with 1 troop on their general
    for player_idx, idx in enumerate(replay['generals']):
        r, c = divmod(idx, w)
        terrain[r, c] = TERRAIN_KING
        ownership[r, c] = player_idx + 1  # 1-indexed
        troop_count[r, c] = 1

    state = GameState(
        map_width=w,
        map_height=h,
        num_players=num_players,
        terrain=terrain,
        ownership=ownership,
        troop_count=troop_count,
        turn=0,
    )
    state.init_discovery()
    return state


def apply_troop_generation(state):
    """
    Apply troop generation for a new turn.

    From the reference game simulator (generals-bots/generals/core/game.py):
    - Owned generals and cities: +1 every ODD turn (turn % 2 == 1)
    - All owned land: +1 every 50 turns (turn % 50 == 49)
    """
    owned_any = state.ownership > 0

    # Owned structures (generals + cities): +1 on odd turns
    if state.turn % 2 == 1:
        structure_mask = (state.terrain == TERRAIN_KING) | (state.terrain == TERRAIN_CITY)
        state.troop_count[owned_any & structure_mask] += 1

    # All owned land: +1 every 50 turns
    if state.turn % 50 == 49:
        state.troop_count[owned_any] += 1



def apply_move(state, start_idx, end_idx, is50):
    """
    Apply a single move: move troops from start to end cell.
    Handles combat and capture.
    """
    w = state.map_width
    h = state.map_height
    start_idx = int(start_idx)
    end_idx = int(end_idx)
    sr, sc = divmod(start_idx, w)
    er, ec = divmod(end_idx, w)

    if er < 0 or er >= h or ec < 0 or ec >= w:
        return

    # Determine how many troops move
    src_troops = state.troop_count[sr, sc]
    if is50:
        moving = src_troops // 2
    else:
        moving = src_troops - 1  # leave 1 behind

    if moving <= 0:
        return

    state.troop_count[sr, sc] -= moving
    src_owner = state.ownership[sr, sc]
    dst_owner = state.ownership[er, ec]

    if dst_owner == src_owner:
        # Friendly — just add troops
        state.troop_count[er, ec] += moving
    else:
        # Combat — attacker wins if moving > defending (strictly greater)
        # Remaining army = abs(defending - moving), regardless of who wins
        defending = state.troop_count[er, ec]
        remaining = abs(defending - moving)
        state.troop_count[er, ec] = remaining

        if moving > defending:
            # Attacker wins — take ownership
            old_owner = dst_owner
            state.ownership[er, ec] = src_owner
            # If we captured a general, all of that player's land transfers
            if state.terrain[er, ec] == TERRAIN_KING and old_owner != 0:
                _capture_player(state, old_owner, src_owner)
                state.terrain[er, ec] = TERRAIN_CITY  # captured general becomes city


def _capture_player(state, loser, winner):
    """When a general is captured, all of the loser's land transfers to the winner."""
    loser_mask = (state.ownership == loser)
    state.ownership[loser_mask] = winner
    state.troop_count[loser_mask] = (state.troop_count[loser_mask] + 1) // 2


def state_to_tensor(state, player):
    """
    Convert game state to input tensor from `player`'s perspective (1-indexed).

    Returns a flat numpy array of shape (5137,):
      - 5 channels * 32 * 32 = 5120 board values
      - 1 turn number
      - 16 global stats (tiles + troops for up to 8 players)
    """
    h, w = state.map_height, state.map_width

    # Padded board channels
    terrain_pad = np.zeros((MAX_H, MAX_W), dtype=np.float32)
    ownership_pad = np.zeros((MAX_H, MAX_W), dtype=np.float32)
    troop_pad = np.zeros((MAX_H, MAX_W), dtype=np.float32)
    fog_pad = np.zeros((MAX_H, MAX_W), dtype=np.float32)
    discovered_pad = np.zeros((MAX_H, MAX_W), dtype=np.float32)
    # Compute fog
    fog = state._get_fog(player)
    discovered = state.discovered[player]

    # Remap ownership so "me" is always 1
    # Build a mapping: player -> 1, others -> 2,3,4,...
    owner_remap = np.zeros(state.num_players + 1, dtype=np.int32)  # 0 stays 0
    owner_remap[player] = 1
    next_id = 2
    for p in range(1, state.num_players + 1):
        if p != player:
            owner_remap[p] = next_id
            next_id += 1

    # Fill padded arrays
    terrain_pad[:h, :w] = state.terrain
    ownership_pad[:h, :w] = owner_remap[state.ownership]
    troop_pad[:h, :w] = np.log1p(state.troop_count)
    fog_pad[:h, :w] = fog.astype(np.float32)
    discovered_pad[:h, :w] = discovered.astype(np.float32)

    # Apply fog: zero out troop counts and ownership on all fogged squares
    fogged_mask = np.zeros((MAX_H, MAX_W), dtype=bool)
    fogged_mask[:h, :w] = fog[:h, :w]
    ownership_pad[fogged_mask] = 0
    troop_pad[fogged_mask] = 0
    # Undiscovered mountains/cities show as unknown obstacles (the '?' tiles)
    obstacle_mask = (terrain_pad == TERRAIN_MOUNTAIN) | (terrain_pad == TERRAIN_CITY)
    discovered_pad_bool = discovered_pad.astype(bool)
    terrain_pad[obstacle_mask & ~discovered_pad_bool] = TERRAIN_UNKNOWN_OBSTACLE

    # Flatten all channels
    board_flat = np.concatenate([
        terrain_pad.flatten(),
        ownership_pad.flatten(),
        troop_pad.flatten(),
        fog_pad.flatten(),
        discovered_pad.flatten(),
    ])

    # Global stats — remap player ordering to match ownership remap
    tiles_owned, total_troops = state.compute_global_stats()
    global_tiles = np.zeros(MAX_PLAYERS, dtype=np.float32)
    global_troops = np.zeros(MAX_PLAYERS, dtype=np.float32)
    for p in range(1, state.num_players + 1):
        remapped = owner_remap[p] - 1  # 0-indexed in global array
        global_tiles[remapped] = tiles_owned[p - 1]
        global_troops[remapped] = total_troops[p - 1]

    global_flat = np.log1p(np.concatenate([global_tiles, global_troops]))

    turn_val = np.array([np.log1p(state.turn)], dtype=np.float32)

    return np.concatenate([board_flat, turn_val, global_flat])


def action_tensor_to_class_index(action_tensor):
    channel, row, col = (action_tensor == 1.0).nonzero(as_tuple=False)[0]
    return channel * 1024 + row * 32 + col


def move_to_action(move, map_width):
    """
    Convert a replay move dict to action label.

    Returns:
      square_index: int (index into 32x32 padded grid)
      split: int (0 or 1)
      direction: int (0=up, 1=down, 2=left, 3=right)
    """
    w = map_width
    start = int(move['start'])
    end = int(move['end'])
    sr, sc = divmod(start, w)
    direction = direction_from_move(start, end, w)

    # Convert to padded 32x32 index
    padded_index = sr * MAX_W + sc

    return padded_index, move['is50'], direction


def replay_to_training_data(filepath):
    """
    Full pipeline: .gioreplay file -> list of (input_tensor, action_label) pairs.

    Returns list of tuples:
      (input_tensor, square_index, split, direction)
    """
    replay = parse_replay(filepath)
    state = init_game_state(replay)
    moves = replay['moves']
    w = replay['mapWidth']

    samples = []
    current_turn = 0

    for move in moves:
        move_turn = move['turn']
        player = move['index'] + 1  # 1-indexed

        # Advance turns: generate troops for completed turns (after their moves)
        while current_turn < move_turn:
            apply_troop_generation(state)
            current_turn += 1
            state.turn = current_turn

        # Snapshot board state BEFORE the move, from this player's perspective
        input_tensor = state_to_tensor(state, player)
        square_idx, split, direction = move_to_action(move, w)
        samples.append((input_tensor, square_idx, split, direction))

        # Apply the move to advance the game state
        apply_move(state, move['start'], move['end'], move['is50'])

        # Update vision/discovery for all players after the move
        state._update_all_vision()

    return samples


def replay_to_all_moves(filepath):
    """
    Simulate full game and return all training samples in training-ready format.

    Returns list of (input_tensor, action_class_index) tuples,
    same format as replay_to_specific_move.
    """
    replay = parse_replay(filepath)
    state = init_game_state(replay)
    moves = replay['moves']
    w = replay['mapWidth']

    samples = []
    current_turn = 0

    for move in moves:
        move_turn = move['turn']
        player = move['index'] + 1

        while current_turn < move_turn:
            apply_troop_generation(state)
            current_turn += 1
            state.turn = current_turn

        input_tensor = state_to_tensor(state, player)
        square_idx, split, direction = move_to_action(move, w)
        row, col = divmod(square_idx, MAX_W)
        channel = direction * 2 + split
        class_index = channel * 1024 + row * 32 + col
        samples.append((torch.tensor(input_tensor), class_index))

        apply_move(state, move['start'], move['end'], move['is50'])
        state._update_all_vision()

    return samples


def replay_to_specific_move(filepath, target_offset):
    """
    Simulate game up to target_offset and return just that one training sample.

    Same as replay_to_training_data but stops early instead of processing
    the entire game — avoids wasting work when you only need one move.

    Returns:
      (input_tensor, action_index) where action_index is a single integer
      (0–8191) representing the chosen action as a class index for CrossEntropyLoss.
    """
    replay = parse_replay(filepath)
    state = init_game_state(replay)
    moves = replay['moves']
    w = replay['mapWidth']

    current_turn = 0

    for i, move in enumerate(moves):
        move_turn = move['turn']
        player = move['index'] + 1

        while current_turn < move_turn:
            apply_troop_generation(state)
            current_turn += 1
            state.turn = current_turn

        if i == target_offset:
            input_tensor = state_to_tensor(state, player)
            square_idx, split, direction = move_to_action(move, w)
            row, col = divmod(square_idx, MAX_W)
            # 8 channels: (up no-split, up split, down no-split, down split,
            #              left no-split, left split, right no-split, right split)
            action_tensor = torch.zeros(8, MAX_H, MAX_W)
            channel = direction * 2 + split
            action_tensor[channel, row, col] = 1.0
            return (torch.tensor(input_tensor), action_tensor_to_class_index(action_tensor))

        apply_move(state, move['start'], move['end'], move['is50'])
        state._update_all_vision()


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python replay_to_tensor.py <path_to_gioreplay>")
        sys.exit(1)

    filepath = sys.argv[1]
    samples = replay_to_training_data(filepath)
    print(f"Generated {len(samples)} training samples")
    if samples:
        tensor, sq, split, direction = samples[0]
        print(f"Input tensor shape: {tensor.shape}")
        print(f"First sample action: square={sq}, split={split}, dir={direction}")

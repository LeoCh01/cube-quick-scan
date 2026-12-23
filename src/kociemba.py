import numpy as np

from src.constants import CUBIE_MOVES


_MOVE_NAMES = tuple(CUBIE_MOVES)
_MOVES = tuple(CUBIE_MOVES[name] for name in _MOVE_NAMES)

_FACE_ORDER = {'U': 0, 'D': 1, 'L': 2, 'R': 3, 'F': 4, 'B': 5}
_OPPOSITE_FACE = (1, 0, 3, 2, 5, 4)
_MOVE_FACES = tuple(_FACE_ORDER[name[0]] for name in _MOVE_NAMES)

_PHASE2_MOVE_NAMES = ('U', 'U2', "U'", 'D', 'D2', "D'", 'R2', 'L2', 'F2', 'B2')
_PHASE2_MOVES = tuple(CUBIE_MOVES[name] for name in _PHASE2_MOVE_NAMES)
_PHASE2_GLOBAL_INDICES = tuple(_MOVE_NAMES.index(name) for name in _PHASE2_MOVE_NAMES)
_PHASE2_FACES = tuple(_FACE_ORDER[name[0]] for name in _PHASE2_MOVE_NAMES)

_MAX_PHASE1_DEPTH = 12
_MAX_PHASE2_DEPTH = 18
_TABLES = None


def _perm_to_rank(perm) -> int:
    n = len(perm)
    rank = 0
    for i in range(n):
        pi = perm[i]
        smaller = 0
        for j in range(i + 1, n):
            if perm[j] < pi:
                smaller += 1
        rank = rank * (n - i) + smaller
    return rank


def _rank_to_perm(rank: int, n: int) -> list[int]:
    items = list(range(n))
    factorials = _FACTORIALS
    perm = []
    for remaining in range(n, 0, -1):
        fact = factorials[remaining - 1]
        index, rank = divmod(rank, fact)
        perm.append(items.pop(index))
    return perm


_FACTORIALS = [1]
for _i in range(1, 13):
    _FACTORIALS.append(_FACTORIALS[-1] * _i)


def _encode_co(co) -> int:
    index = 0
    for value in co[:7]:
        index = index * 3 + value
    return index


def _decode_co(index: int) -> list[int]:
    co = [0] * 8
    total = 0
    for i in range(6, -1, -1):
        co[i] = index % 3
        total += co[i]
        index //= 3
    co[7] = (-total) % 3
    return co


def _encode_eo(eo) -> int:
    index = 0
    for value in eo[:11]:
        index = index * 2 + value
    return index


def _decode_eo(index: int) -> list[int]:
    eo = [0] * 12
    total = 0
    for i in range(10, -1, -1):
        eo[i] = index & 1
        total += eo[i]
        index >>= 1
    eo[11] = total & 1
    return eo


def _make_slice_pos_masks() -> list[int]:
    masks = []
    for a in range(12):
        for b in range(a + 1, 12):
            for c in range(b + 1, 12):
                for d in range(c + 1, 12):
                    masks.append((1 << a) | (1 << b) | (1 << c) | (1 << d))
    return masks


_SLICE_POS_MASKS = _make_slice_pos_masks()
_SLICE_POS_INDEX = {mask: i for i, mask in enumerate(_SLICE_POS_MASKS)}
_SLICE_POS_SOLVED = _SLICE_POS_INDEX[(1 << 8) | (1 << 9) | (1 << 10) | (1 << 11)]


def _encode_slice_pos(ep) -> int:
    mask = 0
    for position, edge in enumerate(ep):
        if edge >= 8:
            mask |= 1 << position
    return _SLICE_POS_INDEX[mask]


def _encode_phase2(cubie) -> tuple[int, int, int]:
    cp = _perm_to_rank(cubie['cp'])
    ud_ep = _perm_to_rank(cubie['ep'][:8])
    slice_ep = _perm_to_rank([edge - 8 for edge in cubie['ep'][8:]])
    return cp, ud_ep, slice_ep


def _build_coordinate_moves():
    co_moves = []
    for index in range(2187):
        co = _decode_co(index)
        row = []
        for move in _MOVES:
            mcp = move['cp']
            mco = move['co']
            new_co = [(co[mcp[i]] + mco[i]) % 3 for i in range(8)]
            row.append(_encode_co(new_co))
        co_moves.append(tuple(row))

    eo_moves = []
    for index in range(2048):
        eo = _decode_eo(index)
        row = []
        for move in _MOVES:
            mep = move['ep']
            meo = move['eo']
            new_eo = [(eo[mep[i]] + meo[i]) % 2 for i in range(12)]
            row.append(_encode_eo(new_eo))
        eo_moves.append(tuple(row))

    slice_pos_moves = []
    all_positions = range(12)
    for mask in _SLICE_POS_MASKS:
        row = []
        for move in _MOVES:
            mep = move['ep']
            new_mask = 0
            for i in all_positions:
                if mask & (1 << mep[i]):
                    new_mask |= 1 << i
            row.append(_SLICE_POS_INDEX[new_mask])
        slice_pos_moves.append(tuple(row))

    perms8 = np.array(
        [_rank_to_perm(index, 8) for index in range(40320)],
        dtype=np.int32,
    )
    shifts8 = np.arange(0, 24, 3, dtype=np.int32)
    perm8_codes = np.sum(perms8 << shifts8, axis=1)
    sorted8 = np.argsort(perm8_codes)
    sorted8_codes = perm8_codes[sorted8]

    def phase2_perm_moves(source_indices) -> list[tuple[int, ...]]:
        columns = []
        for move in _PHASE2_MOVES:
            moved = perms8[:, source_indices(move)]
            moved_codes = np.sum(moved << shifts8, axis=1)
            positions = np.searchsorted(sorted8_codes, moved_codes)
            columns.append(sorted8[positions])
        table = np.stack(columns, axis=1)
        return [tuple(row) for row in table.tolist()]

    cp_moves = phase2_perm_moves(lambda move: move['cp'])
    ud_ep_moves = phase2_perm_moves(lambda move: move['ep'][:8])

    perms4 = np.array(
        [_rank_to_perm(index, 4) for index in range(24)],
        dtype=np.int32,
    )
    shifts4 = np.arange(0, 8, 2, dtype=np.int32)
    perm4_codes = np.sum(perms4 << shifts4, axis=1)
    sorted4 = np.argsort(perm4_codes)
    sorted4_codes = perm4_codes[sorted4]
    columns = []
    for move in _PHASE2_MOVES:
        slice_sources = [index - 8 for index in move['ep'][8:]]
        moved = perms4[:, slice_sources]
        moved_codes = np.sum(moved << shifts4, axis=1)
        positions = np.searchsorted(sorted4_codes, moved_codes)
        columns.append(sorted4[positions])
    slice_ep_moves = [
        tuple(row) for row in np.stack(columns, axis=1).tolist()
    ]

    return co_moves, eo_moves, slice_pos_moves, cp_moves, ud_ep_moves, slice_ep_moves


def _build_pruning_table(rows_a, rows_b, size_b: int, start_a: int, start_b: int,
                         move_count: int) -> bytearray:
    rows_a_np = np.asarray(rows_a, dtype=np.int32)
    rows_b_np = np.asarray(rows_b, dtype=np.int32)
    total = len(rows_a) * size_b
    distances = np.full(total, 255, dtype=np.uint8)
    start = start_a * size_b + start_b
    distances[start] = 0
    frontier = np.array([start], dtype=np.int32)
    depth = 0

    while frontier.size:
        depth += 1
        a = frontier // size_b
        b = frontier % size_b
        next_frontiers = []
        for move_index in range(move_count):
            next_indices = rows_a_np[a, move_index] * size_b + rows_b_np[b, move_index]
            next_indices = next_indices[distances[next_indices] == 255]
            if next_indices.size:
                distances[next_indices] = depth
                next_frontiers.append(next_indices)
        if next_frontiers:
            frontier = np.concatenate(next_frontiers)
        else:
            frontier = np.empty(0, dtype=np.int32)

    return bytearray(distances.tobytes())


class _Tables:
    __slots__ = (
        'co_moves', 'eo_moves', 'slice_pos_moves',
        'cp_moves', 'ud_ep_moves', 'slice_ep_moves',
        'prune_co_slice', 'prune_eo_slice',
        'prune_cp_slice', 'prune_ud_slice',
    )

    def __init__(self):
        (
            self.co_moves,
            self.eo_moves,
            self.slice_pos_moves,
            self.cp_moves,
            self.ud_ep_moves,
            self.slice_ep_moves,
        ) = _build_coordinate_moves()

        self.prune_co_slice = _build_pruning_table(
            self.co_moves, self.slice_pos_moves, 495,
            0, _SLICE_POS_SOLVED, len(_MOVE_NAMES),
        )
        self.prune_eo_slice = _build_pruning_table(
            self.eo_moves, self.slice_pos_moves, 495,
            0, _SLICE_POS_SOLVED, len(_MOVE_NAMES),
        )
        self.prune_cp_slice = _build_pruning_table(
            self.cp_moves, self.slice_ep_moves, 24,
            0, 0, len(_PHASE2_MOVE_NAMES),
        )
        self.prune_ud_slice = _build_pruning_table(
            self.ud_ep_moves, self.slice_ep_moves, 24,
            0, 0, len(_PHASE2_MOVE_NAMES),
        )


def _get_tables() -> _Tables:
    global _TABLES
    if _TABLES is None:
        _TABLES = _Tables()
    return _TABLES


def _apply_phase1_path(cubie, path) -> dict[str, list[int]]:
    cp = list(cubie['cp'])
    ep = list(cubie['ep'])
    for move_index in path:
        move = _MOVES[move_index]
        mcp = move['cp']
        mep = move['ep']
        cp = [cp[mcp[i]] for i in range(8)]
        ep = [ep[mep[i]] for i in range(12)]
    return {
        'cp': cp,
        'co': [0] * 8,
        'ep': ep,
        'eo': [0] * 12,
    }


def _search_phase2(cp: int, ud_ep: int, slice_ep: int, max_depth: int,
                   tables: _Tables) -> list[int] | None:
    cp_moves = tables.cp_moves
    ud_ep_moves = tables.ud_ep_moves
    slice_ep_moves = tables.slice_ep_moves
    prune_cp = tables.prune_cp_slice
    prune_ud = tables.prune_ud_slice
    p2_faces = _PHASE2_FACES
    p2_global = _PHASE2_GLOBAL_INDICES
    opposite = _OPPOSITE_FACE
    path = []

    def dfs(cp_coord: int, ud_coord: int, slice_coord: int,
            depth: int, last_face: int) -> bool:
        if cp_coord == 0 and ud_coord == 0 and slice_coord == 0:
            return True

        if depth == 0:
            return False

        h = prune_cp[cp_coord * 24 + slice_coord]
        h2 = prune_ud[ud_coord * 24 + slice_coord]
        if h2 > h:
            h = h2
        if h > depth:
            return False

        cp_row = cp_moves[cp_coord]
        ud_row = ud_ep_moves[ud_coord]
        slice_row = slice_ep_moves[slice_coord]
        next_depth = depth - 1

        for move_index in range(10):
            face = p2_faces[move_index]
            if face == last_face:
                continue
            if face < last_face and opposite[face] == last_face:
                continue

            next_cp = cp_row[move_index]
            next_ud = ud_row[move_index]
            next_slice = slice_row[move_index]

            h = prune_cp[next_cp * 24 + next_slice]
            h2 = prune_ud[next_ud * 24 + next_slice]
            if h2 > h:
                h = h2
            if h > next_depth:
                continue

            path.append(p2_global[move_index])
            if dfs(next_cp, next_ud, next_slice, next_depth, face):
                return True
            path.pop()

        return False

    h = prune_cp[cp * 24 + slice_ep]
    h2 = prune_ud[ud_ep * 24 + slice_ep]
    start_depth = h2 if h2 > h else h

    for depth in range(start_depth, min(max_depth, _MAX_PHASE2_DEPTH) + 1):
        path.clear()
        if dfs(cp, ud_ep, slice_ep, depth, -1):
            return path
    return None


def _format_solution(move_indices: list[int]) -> str:
    stack: list[list] = []
    for move_index in move_indices:
        name = _MOVE_NAMES[move_index]
        face = name[0]
        turns = 2 if len(name) == 2 and name[1] == '2' else (3 if len(name) == 2 else 1)
        if stack and stack[-1][0] == face:
            combined = (stack[-1][1] + turns) % 4
            if combined == 0:
                stack.pop()
            else:
                stack[-1][1] = combined
        else:
            stack.append([face, turns])

    tokens = []
    for face, turns in stack:
        if turns == 1:
            tokens.append(face)
        elif turns == 2:
            tokens.append(face + '2')
        else:
            tokens.append(face + "'")
    return ' '.join(tokens)


def solve(cubie: dict[str, list[int]], max_depth: int = 30) -> str:
    """Return a solution move string for a Cube.cubie-style state dict.

    The first call builds the transition and pruning tables, which takes a
    moment; later calls reuse them.
    """
    if len(cubie.get('cp', ())) != 8 or len(cubie.get('co', ())) != 8:
        raise ValueError('Invalid corner cubie state')
    if len(cubie.get('ep', ())) != 12 or len(cubie.get('eo', ())) != 12:
        raise ValueError('Invalid edge cubie state')

    tables = _get_tables()

    co = _encode_co(cubie['co'])
    eo = _encode_eo(cubie['eo'])
    slice_pos = _encode_slice_pos(cubie['ep'])

    co_moves = tables.co_moves
    eo_moves = tables.eo_moves
    slice_pos_moves = tables.slice_pos_moves
    prune_co = tables.prune_co_slice
    prune_eo = tables.prune_eo_slice
    phase1_path = []

    def phase1_dfs(co_coord: int, eo_coord: int, slice_coord: int,
                   remaining: int, last_face: int) -> bool:
        if co_coord == 0 and eo_coord == 0 and slice_coord == _SLICE_POS_SOLVED:
            return True

        if remaining == 0:
            return False

        h = prune_co[co_coord * 495 + slice_coord]
        h2 = prune_eo[eo_coord * 495 + slice_coord]
        if h2 > h:
            h = h2
        if h > remaining:
            return False

        co_row = co_moves[co_coord]
        eo_row = eo_moves[eo_coord]
        slice_row = slice_pos_moves[slice_coord]
        next_remaining = remaining - 1

        for move_index in range(18):
            face = _MOVE_FACES[move_index]
            if face == last_face:
                continue
            if face < last_face and _OPPOSITE_FACE[face] == last_face:
                continue

            next_co = co_row[move_index]
            next_eo = eo_row[move_index]
            next_slice = slice_row[move_index]

            h = prune_co[next_co * 495 + next_slice]
            h2 = prune_eo[next_eo * 495 + next_slice]
            if h2 > h:
                h = h2
            if h > next_remaining:
                continue

            phase1_path.append(move_index)
            if phase1_dfs(next_co, next_eo, next_slice, next_remaining, face):
                return True
            phase1_path.pop()

        return False

    start_h = prune_co[co * 495 + slice_pos]
    h2 = prune_eo[eo * 495 + slice_pos]
    if h2 > start_h:
        start_h = h2

    for depth in range(start_h, min(max_depth, _MAX_PHASE1_DEPTH) + 1):
        phase1_path.clear()
        if phase1_dfs(co, eo, slice_pos, depth, -1):
            break
    else:
        raise ValueError(f'No phase-1 solution found within {max_depth} moves')

    phase2_state = _apply_phase1_path(cubie, phase1_path)
    cp, ud_ep, slice_ep = _encode_phase2(phase2_state)
    phase2_path = _search_phase2(
        cp, ud_ep, slice_ep, max_depth - len(phase1_path), tables,
    )
    if phase2_path is None:
        raise ValueError(f'No solution found within {max_depth} moves')

    solution = phase1_path + phase2_path
    return _format_solution(solution)

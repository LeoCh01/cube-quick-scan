from functools import cache
from itertools import combinations, permutations
from pathlib import Path
import numpy as np

from src.constants import CUBIE_MOVES, Cubie

_MOVE_NAMES = tuple(CUBIE_MOVES)
_MOVES = tuple(CUBIE_MOVES[m] for m in _MOVE_NAMES)

_FACE_ORDER = {'U': 0, 'D': 1, 'L': 2, 'R': 3, 'F': 4, 'B': 5}
_OPPOSITE_FACE = (1, 0, 3, 2, 5, 4)
_MOVE_FACES = tuple(_FACE_ORDER[m[0]] for m in _MOVE_NAMES)

_P2_NAMES = ('U', 'U2', "U'", 'D', 'D2', "D'", 'R2', 'L2', 'F2', 'B2')
_P2_MOVES = tuple(CUBIE_MOVES[m] for m in _P2_NAMES)
_P2_GLOBAL = tuple(_MOVE_NAMES.index(m) for m in _P2_NAMES)
_P2_FACES = tuple(_FACE_ORDER[m[0]] for m in _P2_NAMES)

_SLICE_MASKS = tuple(sum(1 << i for i in c) for c in combinations(range(12), 4))
_SLICE_INDEX = {mask: i for i, mask in enumerate(_SLICE_MASKS)}
_SLICE_SOLVED = _SLICE_INDEX[0b111100000000]
_TABLES_PATH = Path(__file__).resolve().parent.parent / 'cache' / 'kociemba_tables_v1.npz'


def _encode_base(arr, base: int) -> int:
    idx = 0
    for v in arr:
        idx = idx * base + v
    return idx


def _decode_base(idx: int, length: int, base: int) -> list[int]:
    arr = [0] * length
    for i in range(length - 2, -1, -1):
        idx, arr[i] = divmod(idx, base)
    arr[-1] = (-sum(arr)) % base
    return arr


def _perm_to_rank(perm) -> int:
    rank = 0
    for i, pi in enumerate(perm):
        rank = rank * (len(perm) - i) + sum(1 for pj in perm[i + 1:] if pj < pi)
    return rank


def _build_perm_moves(n: int, get_indices) -> list[tuple[int, ...]]:
    # 1D bit-packed lookup (O(N log N) once, O(N) per move)
    perms = np.array(list(permutations(range(n))), dtype=np.int32)
    shifts = np.arange(0, 3 * n, 3, dtype=np.int32)
    codes = perms @ (1 << shifts)
    order = np.argsort(codes)
    sorted_codes = codes[order]

    cols = [
        order[np.searchsorted(sorted_codes, perms[:, get_indices(m)] @ (1 << shifts))]
        for m in _P2_MOVES
    ]
    return [tuple(row) for row in np.stack(cols, axis=1).tolist()]


def _build_pruning(moves_a, moves_b, size_b: int, start_a: int, start_b: int) -> bytes:
    a_np = np.asarray(moves_a, dtype=np.int32)
    b_np = np.asarray(moves_b, dtype=np.int32)
    n_moves = a_np.shape[1]
    dist = np.full(len(moves_a) * size_b, 255, dtype=np.uint8)
    start = start_a * size_b + start_b
    dist[start] = 0
    frontier = np.array([start], dtype=np.int32)
    depth = 0

    while frontier.size:
        depth += 1
        a, b = np.divmod(frontier, size_b)
        next_frontiers = []
        for m in range(n_moves):
            nxt = a_np[a, m] * size_b + b_np[b, m]
            nxt = nxt[dist[nxt] == 255]
            if nxt.size:
                dist[nxt] = depth
                next_frontiers.append(nxt)
        frontier = np.concatenate(next_frontiers) if next_frontiers else np.empty(0, dtype=np.int32)

    return dist.tobytes()


def _build_tables():
    co_moves = tuple(
        tuple(_encode_base([(co[m.cp[i]] + m.co[i]) % 3 for i in range(8)][:7], 3) for m in _MOVES)
        for idx in range(2187) for co in (_decode_base(idx, 8, 3),)
    )
    eo_moves = tuple(
        tuple(_encode_base([(eo[m.ep[i]] + m.eo[i]) % 2 for i in range(12)][:11], 2) for m in _MOVES)
        for idx in range(2048) for eo in (_decode_base(idx, 12, 2),)
    )
    slice_moves = tuple(
        tuple(
            _SLICE_INDEX[sum(1 << i for i in range(12) if mask & (1 << m.ep[i]))]
            for m in _MOVES
        )
        for mask in _SLICE_MASKS
    )

    cp_moves = _build_perm_moves(8, lambda m: m.cp)
    ud_moves = _build_perm_moves(8, lambda m: m.ep[:8])
    sp_moves = _build_perm_moves(4, lambda m: [x - 8 for x in m.ep[8:]])

    return (
        co_moves, eo_moves, slice_moves,
        cp_moves, ud_moves, sp_moves,
        _build_pruning(co_moves, slice_moves, 495, 0, _SLICE_SOLVED),
        _build_pruning(eo_moves, slice_moves, 495, 0, _SLICE_SOLVED),
        _build_pruning(cp_moves, sp_moves, 24, 0, 0),
        _build_pruning(ud_moves, sp_moves, 24, 0, 0),
    )


def _save_tables(tables):
    co_moves, eo_moves, slice_moves, cp_moves, ud_moves, sp_moves, p_co, p_eo, p_cp, p_ud = tables
    try:
        _TABLES_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            _TABLES_PATH,
            co_moves=np.asarray(co_moves, dtype=np.uint16),
            eo_moves=np.asarray(eo_moves, dtype=np.uint16),
            slice_moves=np.asarray(slice_moves, dtype=np.uint16),
            cp_moves=np.asarray(cp_moves, dtype=np.uint16),
            ud_moves=np.asarray(ud_moves, dtype=np.uint16),
            sp_moves=np.asarray(sp_moves, dtype=np.uint8),
            prune_co_slice=np.frombuffer(p_co, dtype=np.uint8),
            prune_eo_slice=np.frombuffer(p_eo, dtype=np.uint8),
            prune_cp_slice=np.frombuffer(p_cp, dtype=np.uint8),
            prune_ud_slice=np.frombuffer(p_ud, dtype=np.uint8),
        )
    except OSError:
        pass


def _load_tables():
    with np.load(_TABLES_PATH) as data:
        co_moves = data['co_moves']
        eo_moves = data['eo_moves']
        slice_moves = data['slice_moves']
        cp_moves = data['cp_moves']
        ud_moves = data['ud_moves']
        sp_moves = data['sp_moves']
        p_co = data['prune_co_slice']
        p_eo = data['prune_eo_slice']
        p_cp = data['prune_cp_slice']
        p_ud = data['prune_ud_slice']

        return (
            tuple(map(tuple, co_moves.tolist())),
            tuple(map(tuple, eo_moves.tolist())),
            tuple(map(tuple, slice_moves.tolist())),
            [tuple(row) for row in cp_moves.tolist()],
            [tuple(row) for row in ud_moves.tolist()],
            [tuple(row) for row in sp_moves.tolist()],
            p_co.tobytes(),
            p_eo.tobytes(),
            p_cp.tobytes(),
            p_ud.tobytes(),
        )


@cache
def _get_tables():
    if _TABLES_PATH.exists():
        try:
            return _load_tables()
        except Exception:
            pass
    tables = _build_tables()
    _save_tables(tables)
    return tables


def _ida_star(start_coords, goal_coords, moves_abc, prune_ac, prune_bc, size_c, faces, max_depth):
    ma, mb, mc = moves_abc
    n_moves = len(faces)
    opposite = _OPPOSITE_FACE
    path = []

    def dfs(a: int, b: int, c: int, rem: int, last_face: int) -> bool:
        if rem == 0:
            return (a, b, c) == goal_coords

        ra, rb, rc = ma[a], mb[b], mc[c]
        next_rem = rem - 1
        for m in range(n_moves):
            face = faces[m]
            if face == last_face or (face < last_face and opposite[face] == last_face):
                continue

            na, nb, nc = ra[m], rb[m], rc[m]
            # Lookahead prune BEFORE recursing to avoid ~85% of leaf calls
            h = prune_ac[na * size_c + nc]
            h2 = prune_bc[nb * size_c + nc]
            if (h2 if h2 > h else h) > next_rem:
                continue

            path.append(m)
            if dfs(na, nb, nc, next_rem, face):
                return True
            path.pop()
        return False

    a0, b0, c0 = start_coords
    h = prune_ac[a0 * size_c + c0]
    h2 = prune_bc[b0 * size_c + c0]
    min_d = h2 if h2 > h else h

    for depth in range(min_d, max_depth + 1):
        path.clear()
        if dfs(a0, b0, c0, depth, -1):
            return path
    return None


def _format_solution(indices: list[int]) -> str:
    stack = []
    for idx in indices:
        name = _MOVE_NAMES[idx]
        face = name[0]
        turns = 2 if name.endswith('2') else (3 if name.endswith("'") else 1)
        if stack and stack[-1][0] == face:
            turns = (stack[-1][1] + turns) % 4
            if turns == 0:
                stack.pop()
            else:
                stack[-1][1] = turns
        else:
            stack.append([face, turns])

    suffix = {1: '', 2: '2', 3: "'"}
    return ' '.join(f'{face}{suffix[turns]}' for face, turns in stack)


def solve(cubie: Cubie, max_depth: int = 30) -> str:
    if len(cubie.cp) != 8 or len(cubie.co) != 8:
        raise ValueError('Invalid corner cubie state')
    if len(cubie.ep) != 12 or len(cubie.eo) != 12:
        raise ValueError('Invalid edge cubie state')

    cp, co, ep, eo = cubie

    co_m, eo_m, sl_m, cp_m, ud_m, sp_m, p_co, p_eo, p_cp, p_ud = _get_tables()

    p1_start = (
        _encode_base(co[:7], 3),
        _encode_base(eo[:11], 2),
        _SLICE_INDEX[sum(1 << i for i, e in enumerate(ep) if e >= 8)],
    )
    p1_path = _ida_star(
        p1_start, (0, 0, _SLICE_SOLVED),
        (co_m, eo_m, sl_m), p_co, p_eo, 495,
        _MOVE_FACES, min(max_depth, 12),
    )
    if p1_path is None:
        raise ValueError(f'No phase-1 solution found within {max_depth} moves')

    cp, ep = list(cp), list(ep)
    for m in p1_path:
        mv = _MOVES[m]
        cp = [cp[i] for i in mv.cp]
        ep = [ep[i] for i in mv.ep]

    p2_start = (
        _perm_to_rank(cp),
        _perm_to_rank(ep[:8]),
        _perm_to_rank([e - 8 for e in ep[8:]]),
    )
    p2_path = _ida_star(
        p2_start, (0, 0, 0),
        (cp_m, ud_m, sp_m), p_cp, p_ud, 24,
        _P2_FACES, min(max_depth - len(p1_path), 18),
    )
    if p2_path is None:
        raise ValueError(f'No solution found within {max_depth} moves')

    return _format_solution(p1_path + [_P2_GLOBAL[m] for m in p2_path])

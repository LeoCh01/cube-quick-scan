from typing import NamedTuple

DEBUG = False
TILE = 15
COLOR_DEVIATION = 35
COLOR_SELECT_COUNT = 5
CANNY_T1 = 20
CANNY_T2 = 50
DILATE_ITER = 3

KEY_ESC = 27

FACES: list[str] = ['L', 'F', 'R', 'B', 'U', 'D']
FACE_LABELS: dict[str, str] = {
    'L': 'ORANGE', 'F': 'GREEN', 'R': 'RED', 'B': 'BLUE', 'U': 'WHITE', 'D': 'YELLOW',
}

FACE_POS: dict[str, tuple[int, int]] = {
    'L': (1, 0), 'F': (1, 1), 'R': (1, 2), 'B': (1, 3),
    'U': (0, 1), 'D': (2, 1),
}


CORNER_FACELETS = [
    (('U', 2, 2), ('R', 0, 0), ('F', 0, 2)),
    (('U', 2, 0), ('F', 0, 0), ('L', 0, 2)),
    (('U', 0, 0), ('L', 0, 0), ('B', 0, 2)),
    (('U', 0, 2), ('B', 0, 0), ('R', 0, 2)),
    (('D', 0, 2), ('F', 2, 2), ('R', 2, 0)),
    (('D', 0, 0), ('L', 2, 2), ('F', 2, 0)),
    (('D', 2, 0), ('B', 2, 2), ('L', 2, 0)),
    (('D', 2, 2), ('R', 2, 2), ('B', 2, 0)),
]

EDGE_FACELETS = [
    (('U', 1, 2), ('R', 0, 1)),
    (('U', 2, 1), ('F', 0, 1)),
    (('U', 1, 0), ('L', 0, 1)),
    (('U', 0, 1), ('B', 0, 1)),
    (('D', 1, 2), ('R', 2, 1)),
    (('D', 0, 1), ('F', 2, 1)),
    (('D', 1, 0), ('L', 2, 1)),
    (('D', 2, 1), ('B', 2, 1)),
    (('F', 1, 2), ('R', 1, 0)),
    (('F', 1, 0), ('L', 1, 2)),
    (('B', 1, 2), ('L', 1, 0)),
    (('B', 1, 0), ('R', 1, 2)),
]

class Facelets(NamedTuple):
    L: str
    F: str
    R: str
    B: str
    U: str
    D: str

    @classmethod
    def solved(cls) -> 'Facelets':
        return cls(*(face * 9 for face in FACES))


class Cubie(NamedTuple):
    cp: tuple[int, ...]
    co: tuple[int, ...]
    ep: tuple[int, ...]
    eo: tuple[int, ...]

    @classmethod
    def solved(cls) -> 'Cubie':
        return cls(tuple(range(8)), (0,) * 8, tuple(range(12)), (0,) * 12)


# CW face turns
_BASE_CUBIE_MOVES = {
    'U': Cubie(
        cp=(3, 0, 1, 2, 4, 5, 6, 7),
        co=(0,) * 8,
        ep=(3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11),
        eo=(0,) * 12,
    ),
    'D': Cubie(
        cp=(0, 1, 2, 3, 5, 6, 7, 4),
        co=(0,) * 8,
        ep=(0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11),
        eo=(0,) * 12,
    ),
    'L': Cubie(
        cp=(0, 2, 6, 3, 4, 1, 5, 7),
        co=(0, 1, 2, 0, 0, 2, 1, 0),
        ep=(0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11),
        eo=(0,) * 12,
    ),
    'R': Cubie(
        cp=(4, 1, 2, 0, 7, 5, 6, 3),
        co=(2, 0, 0, 1, 1, 0, 0, 2),
        ep=(8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0),
        eo=(0,) * 12,
    ),
    'F': Cubie(
        cp=(1, 5, 2, 3, 0, 4, 6, 7),
        co=(1, 2, 0, 0, 2, 1, 0, 0),
        ep=(0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11),
        eo=(0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0),
    ),
    'B': Cubie(
        cp=(0, 1, 3, 7, 4, 5, 2, 6),
        co=(0, 0, 1, 2, 0, 0, 2, 1),
        ep=(0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7),
        eo=(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1),
    ),
}


def _compose_cubie_moves(first: Cubie, second: Cubie) -> Cubie:
    cp = tuple(first.cp[second.cp[i]] for i in range(8))
    co = tuple((first.co[second.cp[i]] + second.co[i]) % 3 for i in range(8))
    ep = tuple(first.ep[second.ep[i]] for i in range(12))
    eo = tuple((first.eo[second.ep[i]] + second.eo[i]) % 2 for i in range(12))
    return Cubie(cp, co, ep, eo)


CUBIE_MOVES = {}
for _face, _move in _BASE_CUBIE_MOVES.items():
    CUBIE_MOVES[_face] = _move
    CUBIE_MOVES[_face + '2'] = _compose_cubie_moves(_move, _move)
    CUBIE_MOVES[_face + "'"] = _compose_cubie_moves(_move, CUBIE_MOVES[_face + '2'])


import json
from itertools import product
from time import time
from pathlib import Path

from src.constants import FACES, CORNER_FACELETS, EDGE_FACELETS, CUBIE_MOVES, Cubie, Facelets
from src.kociemba import solve

_COLORS_PATH = Path(__file__).resolve().parent.parent / 'config' / 'colors.json'
_FACE_INDEX = {face: i for i, face in enumerate(FACES)}
_ROTATE_CW = (6, 3, 0, 7, 4, 1, 8, 5, 2)

_CORNER_LOOKUP: dict[tuple[str, str, str], tuple[int, int]] = {}
for _idx, _facelets in enumerate(CORNER_FACELETS):
    _home = tuple(face for face, _, _ in _facelets)
    for _ori in range(3):
        _colors = [''] * 3
        for _k in range(3):
            _colors[(_ori + _k) % 3] = _home[_k]
        _CORNER_LOOKUP[tuple(_colors)] = (_idx, _ori)

_EDGE_LOOKUP: dict[tuple[str, str], tuple[int, int]] = {}
for _idx, _facelets in enumerate(EDGE_FACELETS):
    _home = tuple(face for face, _, _ in _facelets)
    _EDGE_LOOKUP[_home] = (_idx, 0)
    _EDGE_LOOKUP[_home[::-1]] = (_idx, 1)


def _parity(perm: tuple[int, ...]) -> int:
    return sum(
        perm[i] > perm[j]
        for i in range(len(perm))
        for j in range(i + 1, len(perm))
    ) % 2


def _load_colors() -> dict[str, tuple]:
    with open(_COLORS_PATH) as f:
        data = json.load(f)
    return {k: tuple(v) for k, v in data['colors'].items()}


def _save_colors():
    data = {'colors': {k: list(v) for k, v in Cube.colors.items()}}
    with open(_COLORS_PATH, 'w') as f:
        json.dump(data, f, indent=4)


class Cube:
    colors = _load_colors()

    def __init__(self):
        self.cube: Facelets = Facelets.solved()
        self.cubie: Cubie | None = None
        self.set_new_cube()

    @staticmethod
    def set_color(label: str, color: tuple):
        Cube.colors[label] = color
        _save_colors()

    @staticmethod
    def get_approx_color(color: tuple) -> str:
        c0, c1, c2 = color
        closest_label = None
        best_distance = None
        for label, (b, g, r) in Cube.colors.items():
            distance = (c0 - b) ** 2 + (c1 - g) ** 2 + (c2 - r) ** 2
            if best_distance is None or distance < best_distance:
                best_distance = distance
                closest_label = label

        # return closest_label if best_distance ** 0.5 < COLOR_DEVIATION else '.'
        return closest_label

    def set_new_cube(self) -> None:
        self.cube = Facelets.solved()
        self.cubie = Cubie.solved()

    def clear_cube(self) -> None:
        self.cube = Facelets(*('.' * 9 for _ in FACES))
        self.cubie = None

    def solve(self) -> str:
        if not self.cubie:
            self.cube_to_cubie()
        return solve(self.cubie)

    def is_complete(self) -> bool:
        return all('.' not in face for face in self.cube)

    def _orientations(self):
        if not self.is_complete():
            return

        rotations = {}
        for face in FACES:
            faces = [getattr(self.cube, face)]
            for _ in range(3):
                faces.append(''.join(faces[-1][i] for i in _ROTATE_CW))
            rotations[face] = faces

        for rots in product(range(4), repeat=len(FACES)):
            state = Facelets(*(rotations[face][n] for face, n in zip(FACES, rots)))
            try:
                cp, co, ep, eo = self._grids_to_cubie(state)
            except ValueError:
                continue
            if (
                len(set(cp)) == 8 and len(set(ep)) == 12
                and sum(co) % 3 == 0 and sum(eo) % 2 == 0
                and _parity(cp) == _parity(ep)
            ):
                yield rots, state

    def has_valid_orientation(self) -> bool:
        return next(self._orientations(), None) is not None

    def align_faces(self) -> bool:
        matches = list(self._orientations())
        print([dict(zip(FACES, rots)) for rots, _ in matches])
        if not matches:
            return False

        self.cube = matches[0][1]
        self.cube_to_cubie()
        print(self.__str__())
        return True

    def add_face(self, face: str) -> None:
        self.cube = self.cube._replace(**{face[4]: face})
        self.cubie = None

    def cycle_sticker(self, face: str, row: int, col: int) -> None:
        values = (*FACES, '.')
        cells = getattr(self.cube, face)
        index = row * 3 + col
        updated = values[(values.index(cells[index]) + 1) % len(values)]
        self.cube = self.cube._replace(**{face: cells[:index] + updated + cells[index + 1:]})
        self.cubie = None

    @staticmethod
    def _grids_to_cubie(cube: Facelets) -> Cubie:
        cp, co, ep, eo = [], [], [], []

        for facelets in CORNER_FACELETS:
            colors = tuple(cube[_FACE_INDEX[f]][r * 3 + c] for f, r, c in facelets)
            if colors not in _CORNER_LOOKUP:
                raise ValueError('Invalid corner state')
            idx, ori = _CORNER_LOOKUP[colors]
            cp.append(idx)
            co.append(ori)

        for facelets in EDGE_FACELETS:
            colors = tuple(cube[_FACE_INDEX[f]][r * 3 + c] for f, r, c in facelets)
            if colors not in _EDGE_LOOKUP:
                raise ValueError('Invalid edge state')
            idx, ori = _EDGE_LOOKUP[colors]
            ep.append(idx)
            eo.append(ori)

        return Cubie(tuple(cp), tuple(co), tuple(ep), tuple(eo))

    def cube_to_cubie(self) -> None:
        self.cubie = self._grids_to_cubie(self.cube)

    def cubie_to_cube(self) -> None:
        if not self.cubie:
            raise ValueError('Cubie state is empty')

        cp, co, ep, eo = self.cubie
        cells = [['.'] * 9 for _ in FACES]

        for face, idx in _FACE_INDEX.items():
            cells[idx][4] = face

        for facelets, idx, ori in zip(CORNER_FACELETS, cp, co):
            for k, (color, _, _) in enumerate(CORNER_FACELETS[idx]):
                face, row, col = facelets[(k + ori) % 3]
                cells[_FACE_INDEX[face]][row * 3 + col] = color

        for facelets, idx, ori in zip(EDGE_FACELETS, ep, eo):
            for k, (color, _, _) in enumerate(EDGE_FACELETS[idx]):
                face, row, col = facelets[(k + ori) % 2]
                cells[_FACE_INDEX[face]][row * 3 + col] = color

        self.cube = Facelets(*(''.join(face) for face in cells))

    def apply_moves(self, moves: str) -> None:
        cp, co, ep, eo = self.cubie
        for token in moves.split():
            if token not in CUBIE_MOVES:
                raise ValueError(f'Invalid move: {token}')
            mcp, mco, mep, meo = CUBIE_MOVES[token]
            cp = tuple(cp[i] for i in mcp)
            co = tuple((co[mcp[i]] + mco[i]) % 3 for i in range(8))
            ep = tuple(ep[i] for i in mep)
            eo = tuple((eo[mep[i]] + meo[i]) % 2 for i in range(12))

        self.cubie = Cubie(cp, co, ep, eo)
        self.cubie_to_cube()

    def __str__(self) -> str:
        pad = ' ' * 9

        def colored_char(char: str) -> str:
            if char not in Cube.colors:
                return char
            b, g, r = (int(max(0, min(255, value))) for value in Cube.colors[char])
            return f'\033[48;2;{r};{g};{b}m   \033[0m'

        def row_str(face: str, row: int) -> str:
            line = getattr(self.cube, face)[row * 3:row * 3 + 3]
            return ''.join(colored_char(c) for c in line)

        res = [pad + row_str('U', row) for row in range(3)]
        res += [''.join(row_str(face, row) for face in FACES[:4]) for row in range(3)]
        res += [pad + row_str('D', row) for row in range(3)]
        return '\n'.join(res)


if __name__ == "__main__":
    cube = Cube()
    cube.apply_moves("F")
    print(cube)

    st = time()
    sol = solve(cube.cubie)
    print(f"Solution: {sol}")
    print(f"Moves count: {len(sol.split())}")
    print(f"Time taken: {time() - st:.6f}s")


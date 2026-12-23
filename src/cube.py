import json
from time import time
from pathlib import Path

from src.constants import FACES, COLOR_DEVIATION, CORNER_FACELETS, EDGE_FACELETS, CUBIE_MOVES, Cubie
from src.kociemba import solve as solve1
from src.kociemba2 import solve as solve2

_COLORS_PATH = Path(__file__).resolve().parent.parent / 'config' / 'colors.json'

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
        self.cube: dict[str, list[list[str]]] = {}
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

    @staticmethod
    def _make_grid(fill: str) -> list[list[str]]:
        return [[fill] * 3 for _ in range(3)]

    def set_new_cube(self) -> None:
        self.cube = {face: self._make_grid(face) for face in FACES}
        self.cubie = Cubie.solved()

    def clear_cube(self) -> None:
        self.cube = {face: self._make_grid('.') for face in FACES}
        self.cubie = None

    def is_complete(self) -> bool:
        return all(
            sum(c != '.' for row in grid for c in row) == 9
            for grid in self.cube.values()
        )

    def add_face(self, face: str) -> bool:
        face_key = face[4]
        if face_key not in self.cube:
            return False
        self.cube[face_key] = [[face[i * 3 + j] for j in range(3)] for i in range(3)]
        return True

    def cube_to_cubie(self) -> None:
        cp, co, ep, eo = [], [], [], []

        for facelets in CORNER_FACELETS:
            colors = tuple(self.cube[f][r][c] for f, r, c in facelets)
            if colors not in _CORNER_LOOKUP:
                raise ValueError('Invalid corner state')
            idx, ori = _CORNER_LOOKUP[colors]
            cp.append(idx)
            co.append(ori)

        for facelets in EDGE_FACELETS:
            colors = tuple(self.cube[f][r][c] for f, r, c in facelets)
            if colors not in _EDGE_LOOKUP:
                raise ValueError('Invalid edge state')
            idx, ori = _EDGE_LOOKUP[colors]
            ep.append(idx)
            eo.append(ori)

        self.cubie = Cubie(tuple(cp), tuple(co), tuple(ep), tuple(eo))

    def cubie_to_cube(self) -> None:
        if not self.cubie:
            raise ValueError('Cubie state is empty')

        cp, co, ep, eo = self.cubie

        for face in FACES:
            self.cube[face][1][1] = face

        for facelets, idx, ori in zip(CORNER_FACELETS, cp, co):
            for k, (color, _, _) in enumerate(CORNER_FACELETS[idx]):
                face, row, col = facelets[(k + ori) % 3]
                self.cube[face][row][col] = color

        for facelets, idx, ori in zip(EDGE_FACELETS, ep, eo):
            for k, (color, _, _) in enumerate(EDGE_FACELETS[idx]):
                face, row, col = facelets[(k + ori) % 2]
                self.cube[face][row][col] = color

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
        p = ''
        p2 = ''
        v = 3

        def colored_char(char: str) -> str:
            if char not in Cube.colors:
                return char
            b, g, r = (int(max(0, min(255, v))) for v in Cube.colors[char])
            return f'\033[48;2;{r};{g};{b}m{'   '}\033[0m'  # v
        
        def row_str(face: str, row: int) -> str:
            return f'{p}'.join(colored_char(c) for c in self.cube[face][row])

        res = []
        for row in range(3):
            res.append(' ' * (v * 3 + len(p) * 2 + len(p2)) + row_str('U', row))
        for row in range(3):
            res.append(f'{p2}'.join(row_str(face, row) for face in FACES[:4]))
        for row in range(3):
            res.append(' ' * (v * 3 + len(p) * 2 + len(p2)) + row_str('D', row))

        return '\n'.join(res)


if __name__ == "__main__":
    cube = Cube()
    cube.clear_cube()

    for face in FACES:
        cube.add_face(face * 9)

    cube.cube_to_cubie()

    cube.apply_moves("U R U' L2 D F2 B' R2 D' L F' B2 U2")
    print(cube)

    st = time()
    sol1 = solve1(cube.cubie)
    print(f"Solution 1: {sol1}")
    print(f"Time taken for solve1: {time() - st:.6f} seconds")

    st = time()
    sol2 = solve2(cube.cubie)
    print(f"Solution 2: {sol2}")
    print(f"Time taken for solve2: {time() - st:.6f} seconds")

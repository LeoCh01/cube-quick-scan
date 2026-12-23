import json
from time import time
import numpy as np
from pathlib import Path

from src.constants import FACES, COLOR_DEVIATION, CORNER_FACELETS, EDGE_FACELETS, CUBIE_MOVES
from src.kociemba import solve as solve1
from src.kociemba2 import solve as solve2

_COLORS_PATH = Path(__file__).resolve().parent.parent / 'config' / 'colors.json'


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
        self.cubie: dict[str, list[int]] = {}
        self.set_new_cube()

    @staticmethod
    def set_color(label: str, color: tuple):
        Cube.colors[label] = color
        _save_colors()

    @staticmethod
    def get_approx_color(color: tuple) -> str:
        target = np.asarray(color)
        distances = {
            label: float(np.linalg.norm(target - np.asarray(c)))
            for label, c in Cube.colors.items()
        }
        closest_label = min(distances, key=distances.get)

        # return closest_label if distances[closest_label] < COLOR_DEVIATION else '.'
        return closest_label

    @staticmethod
    def _make_grid(fill: str) -> list[list[str]]:
        return [[fill] * 3 for _ in range(3)]

    def set_new_cube(self) -> None:
        self.cube = {face: self._make_grid(face) for face in FACES}
        self.cubie = {
            'ep': list(range(12)),
            'eo': [0] * 12,
            'cp': list(range(8)),
            'co': [0] * 8,
        }

    def clear_cube(self) -> None:
        self.cube = {face: self._make_grid('.') for face in FACES}
        self.cubie = {}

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
        cubie: dict[str, list[int]] = {'ep': [], 'eo': [], 'cp': [], 'co': []}

        for facelets in CORNER_FACELETS:
            colors = [self.cube[f][r][c] for f, r, c in facelets]
            ori = next((i for i, color in enumerate(colors) if color in 'UD'), None)
            if ori is None:
                raise ValueError('Invalid corner state')

            idx = next(
                (
                    i for i, home in enumerate(CORNER_FACELETS)
                    if all(
                        home_color == colors[(ori + k) % 3]
                        for k, (home_color, _, _) in enumerate(home)
                    )
                ),
                None,
            )
            if idx is None:
                raise ValueError('Invalid corner state')

            cubie['cp'].append(idx)
            cubie['co'].append(ori)

        for facelets in EDGE_FACELETS:
            colors = [self.cube[f][r][c] for f, r, c in facelets]
            for idx, home in enumerate(EDGE_FACELETS):
                home_colors = [f for f, _, _ in home]
                if colors == home_colors:
                    cubie['ep'].append(idx)
                    cubie['eo'].append(0)
                    break
                if colors == home_colors[::-1]:
                    cubie['ep'].append(idx)
                    cubie['eo'].append(1)
                    break
            else:
                raise ValueError('Invalid edge state')

        self.cubie = cubie

    def cubie_to_cube(self) -> None:
        if not self.cubie:
            raise ValueError('Cubie state is empty')

        for face in FACES:
            self.cube[face][1][1] = face

        for facelets, idx, ori in zip(CORNER_FACELETS, self.cubie['cp'], self.cubie['co']):
            for k, (color, _, _) in enumerate(CORNER_FACELETS[idx]):
                face, row, col = facelets[(k + ori) % 3]
                self.cube[face][row][col] = color

        for facelets, idx, ori in zip(EDGE_FACELETS, self.cubie['ep'], self.cubie['eo']):
            for k, (color, _, _) in enumerate(EDGE_FACELETS[idx]):
                face, row, col = facelets[(k + ori) % 2]
                self.cube[face][row][col] = color

    def apply_moves(self, moves: str) -> None:
        parsed = []
        for token in moves.split():
            if token not in CUBIE_MOVES:
                raise ValueError(f'Invalid move: {token}')
            parsed.append(token)

        for token in parsed:
            self._apply_cubie_move(CUBIE_MOVES[token])

        self.cubie_to_cube()

    def _apply_cubie_move(self, move: dict[str, list[int]]) -> None:
        cubie = self.cubie
        ep, eo = cubie['ep'], cubie['eo']
        cp, co = cubie['cp'], cubie['co']
        m_ep, m_eo = move['ep'], move['eo']
        m_cp, m_co = move['cp'], move['co']

        cubie['ep'] = [ep[m_ep[i]] for i in range(12)]
        cubie['eo'] = [(eo[m_ep[i]] + m_eo[i]) % 2 for i in range(12)]
        cubie['cp'] = [cp[m_cp[i]] for i in range(8)]
        cubie['co'] = [(co[m_cp[i]] + m_co[i]) % 3 for i in range(8)]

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

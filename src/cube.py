import json
import numpy as np
from pathlib import Path

from src.constants import VALID_CUBIES, CUBIES, COLOR_DEVIATION, FACE_KEY, FACE_KEY2

_ROOT_DIR = Path(__file__).resolve().parent.parent
_COLORS_PATH = _ROOT_DIR / 'config' / 'colors.json'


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
        self.cube: dict[str, list[list[str]]] | None = None
        self.cube2: list[int] = []  # TODO
        self._candidates: dict[str, list[list[list[str]]]] = {}
        self.set_new_cube()

    @staticmethod
    def set_color(label: str, color: tuple):
        Cube.colors[label] = color
        _save_colors()

    @staticmethod
    def get_approx_color(color: tuple) -> str:
        min_dist = float('inf')
        closest_label = '.'
        for label, c in Cube.colors.items():
            dist = np.linalg.norm(np.array(color) - np.array(c))
            if dist < min_dist:
                min_dist = dist
                closest_label = label
        return closest_label if min_dist < COLOR_DEVIATION else '.'

    def set_new_cube(self) -> None:
        self.cube = {f: [[f] * 3 for _ in range(3)] for f in ['L', 'F', 'R', 'B', 'U', 'D']}
        self._candidates = {}

    def clear_cube(self) -> None:
        self.cube = {f: [['.'] * 3 for _ in range(3)] for f in ['L', 'F', 'R', 'B', 'U', 'D']}
        self._candidates = {}

    def scanned_faces(self) -> int:
        return len(self._candidates)

    def is_complete(self) -> bool:
        return self.scanned_faces() == 6 and all(
            Cube._count_known(candidates[0]) == 9 for candidates in self._candidates.values()
        )

    @staticmethod
    def _rotate_90cw(grid: list) -> list:
        return [[grid[2 - j][i] for j in range(3)] for i in range(3)]

    def _is_valid(self) -> bool:
        seen: set[int] = set()
        for stickers in CUBIES:
            mask = 0
            for face, i, j in stickers:
                c = self.cube[face][i][j]
                if c == '.':
                    break
                mask |= 1 << (ord(c) - ord('A'))
            else:
                if mask not in VALID_CUBIES or mask in seen:
                    return False
                seen.add(mask)
        return True

    def _try_orientation(self) -> bool:  # find working cube configuration
        face_keys = list(self._candidates.keys())

        for fk in face_keys:
            self.cube[fk] = [['.'] * 3 for _ in range(3)]

        def backtrack(i: int) -> bool:
            if i == len(face_keys):
                return True
            fk = face_keys[i]
            for candidate in self._candidates[fk]:
                self.cube[fk] = candidate
                if self._is_valid():
                    if backtrack(i + 1):
                        return True
            self.cube[fk] = [['.'] * 3 for _ in range(3)]
            return False

        if backtrack(0):
            return True

        return False

    def _try_construct(self) -> bool:
        """
        try to construct the cube by filling in the unknown stickers based on the known ones.
        look for partial cubies and fill in the missing stickers. repeat until no more progress can be made.
        :return:
        """
        pass

    @staticmethod
    def _count_known(grid: list[list[str]]) -> int:
        return sum(c != '.' for row in grid for c in row)

    def add_face(self, face: str, is_color: bool = True) -> bool:
        if is_color:
            face = ''.join(FACE_KEY.get(c, c) for c in face)
        face_key = face[4]
        grid = [[face[i * 3 + j] for j in range(3)] for i in range(3)]

        existing = self._candidates.get(face_key)
        if existing is not None:
            existing_grid = existing[0]
            if Cube._count_known(existing_grid) == 9:
                return False
            if Cube._count_known(grid) < Cube._count_known(existing_grid):
                return False

        prev_cube = {fk: [row[:] for row in grid] for fk, grid in self.cube.items()}
        prev_candidates = {
            fk: [[row[:] for row in candidate] for candidate in candidates]
            for fk, candidates in self._candidates.items()
        }

        self._candidates[face_key] = [grid]
        for _ in range(3):
            self._candidates[face_key].append(Cube._rotate_90cw(self._candidates[face_key][-1]))

        if self._try_orientation():
            self._try_construct()

            return True

        # face failed, restore previous state
        self._candidates = prev_candidates
        self.cube = prev_cube
        return False

    def __str__(self) -> str:
        if self.cube is None:
            return 'Cube not initialized'

        res = []
        for row in range(3):
            res.append(' ' * 6 + ' '.join(FACE_KEY2[x] for x in self.cube['U'][row]))
        for row in range(3):
            res.append(
                ' '.join(FACE_KEY2[x] for x in self.cube['L'][row]) + ' ' +
                ' '.join(FACE_KEY2[x] for x in self.cube['F'][row]) + ' ' +
                ' '.join(FACE_KEY2[x] for x in self.cube['R'][row]) + ' ' +
                ' '.join(FACE_KEY2[x] for x in self.cube['B'][row])
            )
        for row in range(3):
            res.append(' ' * 6 + ' '.join(FACE_KEY2[x] for x in self.cube['D'][row]))

        return '\n'.join(res)


if __name__ == "__main__":
    cube = Cube()
    cube.clear_cube()

    cube.add_face("YYYYYYYYY")
    cube.add_face("OOOOOOOOO")
    cube.add_face("GGGGGGGGG")
    cube.add_face("RRRRRRRRR")
    cube.add_face("BBBBBBBBB")
    cube.add_face("WWWWWWWWW")
    print(cube)

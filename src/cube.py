import json
import numpy as np
from pathlib import Path

from src.constants import FACE_KEY, VALID_CUBIES, CUBIES

_COLORS_PATH = Path('config/colors.json')


def _load_colors() -> dict[str, tuple]:
    with open(_COLORS_PATH) as f:
        data = json.load(f)
    colors = {k: tuple(v) for k, v in data['colors'].items()}
    return colors


def _save_colors():
    data = {'colors': {k: list(v) for k, v in Cube.colors.items()}}
    with open(_COLORS_PATH, 'w') as f:
        json.dump(data, f, indent=4)


def _cubie_mask(colors: str) -> int:
    mask = 0
    for c in colors:
        mask |= 1 << (ord(c) - ord('A'))
    return mask


class Cube:
    color_approx_dist = 50
    colors = _load_colors()

    def __init__(self):
        self.cube: dict[str, list[list[str]]] | None = None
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
        return closest_label if min_dist < Cube.color_approx_dist else '.'

    def set_new_cube(self) -> None:
        self.cube = {
            'L': [['O'] * 3 for _ in range(3)],
            'F': [['G'] * 3 for _ in range(3)],
            'R': [['R'] * 3 for _ in range(3)],
            'B': [['B'] * 3 for _ in range(3)],
            'U': [['W'] * 3 for _ in range(3)],
            'D': [['Y'] * 3 for _ in range(3)],
        }
        self._candidates = {}

    def clear_cube(self) -> None:
        self.cube = {f: [['.'] * 3 for _ in range(3)] for f in ['L', 'F', 'R', 'B', 'U', 'D']}
        self._candidates = {}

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

    def _solve_candidates(self) -> bool:  # find working cube configuration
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

    def add_face(self, face: str) -> bool:
        face_key = FACE_KEY[face[4]]
        if face_key in self._candidates:
            return False

        prev_cube = {fk: [row[:] for row in grid] for fk, grid in self.cube.items()}

        grid = [[face[i * 3 + j] for j in range(3)] for i in range(3)]
        self._candidates[face_key] = [grid]
        for _ in range(3):
            self._candidates[face_key].append(Cube._rotate_90cw(self._candidates[face_key][-1]))

        if self._solve_candidates():
            return True

        # face failed, restore previous state
        del self._candidates[face_key]
        self.cube = prev_cube
        return False

    def __str__(self) -> str:
        if self.cube is None:
            return 'Cube not initialized'

        res = []
        for row in range(3):
            res.append(' ' * 6 + ' '.join(self.cube['U'][row]))
        for row in range(3):
            res.append(
                ' '.join(self.cube['L'][row]) + ' ' +
                ' '.join(self.cube['F'][row]) + ' ' +
                ' '.join(self.cube['R'][row]) + ' ' +
                ' '.join(self.cube['B'][row])
            )
        for row in range(3):
            res.append(' ' * 6 + ' '.join(self.cube['D'][row]))

        return '\n'.join(res)


if __name__ == "__main__":
    cube = Cube()
    cube.clear_cube()

    cube.add_face("YYYYYYYYY")
    cube.add_face("OROOOOOOO")
    cube.add_face("RRBRRORRG")
    cube.add_face("RBBBBRRBB")
    cube.add_face("WWWWWWWWW")
    cube.add_face("GGGGGGGGR")
    print(cube)

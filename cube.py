import numpy as np


class Cube:
    color_approx_dist = 50
    colors = {
        'O': (0, 165, 255),
        'G': (0, 255, 0),
        'R': (0, 0, 255),
        'B': (255, 0, 0),
        'W': (255, 255, 255),
        'Y': (0, 255, 255),
    }
    FACE_KEY = {
        'O': 'L',
        'G': 'F',
        'R': 'R',
        'B': 'B',
        'W': 'U',
        'Y': 'D',
    }
    NEIGHBORS = {
        'G': {'U': 'W', 'D': 'Y', 'L': 'O', 'R': 'R'},
        'R': {'U': 'W', 'D': 'Y', 'L': 'G', 'R': 'B'},
        'B': {'U': 'W', 'D': 'Y', 'L': 'R', 'R': 'O'},
        'O': {'U': 'W', 'D': 'Y', 'L': 'B', 'R': 'G'},
        'W': {'U': 'B', 'D': 'G', 'L': 'O', 'R': 'R'},
        'Y': {'U': 'G', 'D': 'B', 'L': 'O', 'R': 'R'},
    }

    def __init__(self):
        self.cube = None
        self.set_new_cube()
        self.is_set = True

    @staticmethod
    def cf(label):
        return Cube.FACE_KEY[label]

    @staticmethod
    def set_color(label, color):
        Cube.colors[label] = color

    @staticmethod
    def get_approx_color(color):
        min_dist = float('inf')
        closest_label = None

        for label, c in Cube.colors.items():
            dist = np.linalg.norm(np.array(color) - np.array(c))

            if dist < min_dist:
                min_dist = dist
                closest_label = label

        return closest_label if min_dist < Cube.color_approx_dist else None

    def set_new_cube(self):
        self.cube = {
            'L': [['O'] * 3 for _ in range(3)],
            'F': [['G'] * 3 for _ in range(3)],
            'R': [['R'] * 3 for _ in range(3)],
            'B': [['B'] * 3 for _ in range(3)],
            'U': [['W'] * 3 for _ in range(3)],
            'D': [['Y'] * 3 for _ in range(3)],
        }

    def clear_cube(self):
        self.cube = {f: [['.'] * 3 for _ in range(3)] for f in ['L', 'F', 'R', 'B', 'U', 'D']}
        self.is_set = False

    def add_face(self, face: str):  # index i, j: 00 01 02 10 11 12 20 21 22
        f = self.cube[Cube.FACE_KEY[face[4]]]
        if self.is_set or f[0][0] != '.':
            return

        for i in range(3):
            for j in range(3):
                f[i][j] = face[i * 3 + j]

        # TODO

    def __str__(self):
        if self.cube is None:
            return "Cube not initialized"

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

    cube.add_face("OOOOROOOO")
    print(cube)
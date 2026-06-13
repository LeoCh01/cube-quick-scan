FACE_KEY: dict[str, str] = {
    'O': 'L',
    'G': 'F',
    'R': 'R',
    'B': 'B',
    'W': 'U',
    'Y': 'D',
}

FACE_LIST: list[list[str]] = [
    ['O', 'L'],
    ['G', 'F'],
    ['R', 'R'],
    ['B', 'B'],
    ['W', 'U'],
    ['Y', 'D'],
]

COLOR_LABELS: list[str] = [
    'ORANGE',
    'GREEN',
    'RED',
    'BLUE',
    'WHITE',
    'YELLOW',
]

NEIGHBORS: dict[str, dict[str, str]] = {
    'G': {'U': 'W', 'D': 'Y', 'L': 'O', 'R': 'R'},
    'R': {'U': 'W', 'D': 'Y', 'L': 'G', 'R': 'B'},
    'B': {'U': 'W', 'D': 'Y', 'L': 'R', 'R': 'O'},
    'O': {'U': 'W', 'D': 'Y', 'L': 'B', 'R': 'G'},
    'W': {'U': 'B', 'D': 'G', 'L': 'O', 'R': 'R'},
    'Y': {'U': 'G', 'D': 'B', 'L': 'O', 'R': 'R'},
}

TILE = 15
COLOR_DEVIATION = 10
COLOR_SELECT_COUNT = 4

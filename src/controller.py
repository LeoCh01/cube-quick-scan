import cv2
from enum import Enum

from src.constants import TILE, COLOR_LABELS, FACE_LIST
from src.cube import Cube
from src.vision import get_contours, get_avg_color, find_face_contours, sample_face_from_contours, add_text, draw_cube


class State(Enum):
    IDLE = 1
    COLOR_CALIBRATE = 2
    SCAN = 3


class Controller:
    def __init__(self):
        self.state = State.IDLE
        self.color_state = 0

    def handle(self, key, img, cube):
        if key == ord('q'):
            return False

        match self.state:
            case State.IDLE:
                if key == ord('c'):
                    self.state = State.COLOR_CALIBRATE
                elif key == ord('s'):
                    cube.clear_cube()
                    self.state = State.SCAN
            case State.COLOR_CALIBRATE:
                self.handle_color_calibration(key, img)
            case State.SCAN:
                self.handle_scan(key, img, cube)

        return True

    def handle_color_calibration(self, key, img):
        if key == 27:  # ESC
            self.state = State.IDLE
            return

        contours_list = get_contours(img)
        for c in contours_list:
            cv2.drawContours(img, [c[0]], -1, (0, 255, 0), 2)

        col = get_avg_color(img, contours_list)

        if key == ord(' '):
            if col is not None:
                print(f'Calibrated {COLOR_LABELS[self.color_state]}: {col}')
                Cube.set_color(COLOR_LABELS[self.color_state][0], col)
        elif key == 2424832:  # up arrow
            self.color_state = (6 + self.color_state - 1) % 6
        elif key == 2555904:  # down arrow
            self.color_state = (self.color_state + 1) % 6

    def handle_scan(self, key, img, cube: Cube):
        if key == 27:  # ESC
            self.state = State.IDLE
            return

        raw = cv2.flip(img, 1)  # undo display flip for correct detection
        w = img.shape[1]

        contours_list = get_contours(raw)
        if not contours_list:
            add_text(img, 'Searching for a face...', (TILE, TILE * 4))
            return

        face_grid = find_face_contours(contours_list)
        if face_grid is None:
            add_text(img, 'Need all 9 stickers of one face in view', (TILE, TILE * 4))
            return

        for row in face_grid:
            for item in row:
                mirrored = item['contour'].copy()
                mirrored[:, :, 0] = w - 1 - mirrored[:, :, 0]
                cv2.drawContours(img, [mirrored], -1, (0, 255, 0), 2)

        face = sample_face_from_contours(raw, face_grid)
        unstable = face.count('.')

        if face[4] == '.':
            add_text(img, 'Center color unstable; hold face steady', (TILE, TILE * 4))
        elif cube.add_face(face):
            print(f'Scanned face {cube.scanned_faces()}/6: {face}')

        if unstable:
            add_text(img, f'Unstable stickers this frame: {unstable}', (TILE, TILE * 5))

        add_text(img, f'Scanned {cube.scanned_faces()}/6', (TILE, TILE * 4))

        if cube.is_complete():
            self.state = State.IDLE
            print('Cube scan complete')

    def draw_ui(self, img, cube: Cube):
        highlight_face = FACE_LIST[self.color_state][1] if self.state == State.COLOR_CALIBRATE else None
        draw_cube(cube, img, highlight_face)

        add_text(img, 'Press "q" to quit', (img.shape[1] - 120, img.shape[0] - TILE))

        if self.state == State.IDLE:
            add_text(img, '"c" -> Calibrate color', (TILE, TILE))
            add_text(img, '"s" -> Scan cube faces', (TILE, TILE * 2))
        elif self.state == State.COLOR_CALIBRATE:
            add_text(img, f'Calibrating: ({COLOR_LABELS[self.color_state]})', (img.shape[1] - 150, TILE))
            add_text(img, '"ESC" -> Back', (TILE, TILE))
            add_text(img, '"SPACE" -> Set', (TILE, TILE * 2))
            add_text(img, 'LEFT/RIGHT -> Switch color', (TILE, TILE * 3))
        elif self.state == State.SCAN:
            add_text(img, 'Scanning cube', (img.shape[1] - 110, TILE))
            add_text(img, '"ESC" -> Back', (TILE, TILE))
            add_text(img, f'Faces scanned: {cube.scanned_faces()}/6', (TILE, TILE * 2))


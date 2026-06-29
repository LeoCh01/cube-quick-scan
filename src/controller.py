import cv2
from enum import Enum

from src.constants import TILE, FACES, FACE_LABELS, FACE_POS, STICKER_CYCLE, KEY_ESC
from src.cube import Cube
from src.vision import get_contours, get_avg_color, find_face_contours, sample_face_from_contours, add_text, draw_cube, draw_big_face


class State(Enum):
    IDLE = 1
    COLOR_CALIBRATE = 2
    SCAN = 3


class Controller:
    def __init__(self):
        self.state = State.IDLE
        self.color_state = 0
        self._mouse_x = -1
        self._mouse_y = -1
        self._mouse_click = False
        self.selected_face = None

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._mouse_x = x
            self._mouse_y = y
            self._mouse_click = True

    def handle(self, key, img, cube):
        if key == ord('q'):
            return False

        match self.state:
            case State.IDLE:
                if key == ord('c'):
                    self.state = State.COLOR_CALIBRATE
                    cube.set_new_cube()
                elif key == ord('s'):
                    cube.clear_cube()
                    self.selected_face = None
                    self.state = State.SCAN
            case State.COLOR_CALIBRATE:
                self.handle_color_calibration(key, img)
            case State.SCAN:
                self.handle_scan(key, img, cube)

        return True

    def handle_color_calibration(self, key, img):
        if key == KEY_ESC:
            self.state = State.IDLE
            return

        if self._mouse_click:
            self._process_calibrate_click(img)
            self._mouse_click = False

        contours_list = get_contours(img)
        for c in contours_list:
            cv2.drawContours(img, [c[0]], -1, (0, 255, 0), 2)

        col = get_avg_color(img, contours_list)

        if key == ord(' '):
            if col is not None:
                print(f'Calibrated {FACE_LABELS[self.color_state]}: {col}')
                Cube.set_color(FACES[self.color_state], col)

    def handle_scan(self, key, img, cube: Cube):
        if key == KEY_ESC:
            self.selected_face = None
            self.state = State.IDLE
            return

        if self._mouse_click:
            self._process_scan_click(img, cube)
            self._mouse_click = False

        raw = cv2.flip(img, 1)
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

        if self.selected_face is not None:
            return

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

    def _face_from_pos(self, img, x, y):
        for face, (row, col) in FACE_POS.items():
            fx = col * 3 * TILE + TILE
            fy = img.shape[0] - 10 * TILE + row * 3 * TILE
            if fx <= x <= fx + 3 * TILE and fy <= y <= fy + 3 * TILE:
                return face
        return None

    def _process_calibrate_click(self, img):
        face = self._face_from_pos(img, self._mouse_x, self._mouse_y)
        if face is not None:
            self.color_state = FACES.index(face)

    def _process_scan_click(self, img, cube):
        x, y = self._mouse_x, self._mouse_y

        face = self._face_from_pos(img, x, y)
        if face is not None:
            self.selected_face = face if self.selected_face != face else None
            return

        if self.selected_face is not None:
            for i in range(3):
                for j in range(3):
                    sx, sy, _, _ = self._big_face_rect(img)
                    sx += j * TILE * 2
                    sy += i * TILE * 2
                    if sx <= x <= sx + TILE * 2 and sy <= y <= sy + TILE * 2:
                        current = cube.cube[self.selected_face][i][j]
                        idx = STICKER_CYCLE.index(current) if current in STICKER_CYCLE else 0
                        cube.cube[self.selected_face][i][j] = STICKER_CYCLE[(idx + 1) % len(STICKER_CYCLE)]
                        return

        self.selected_face = None

    @staticmethod
    def _big_face_rect(img):
        h, w = img.shape[:2]
        return (w - 5 * TILE * 2, h // 2 - 3 * TILE * 2 // 2, 3 * TILE * 2, 3 * TILE * 2)

    def draw_ui(self, img, cube: Cube):
        highlight_face = None
        if self.state == State.COLOR_CALIBRATE:
            highlight_face = FACES[self.color_state]
        elif self.state == State.SCAN and self.selected_face is not None:
            highlight_face = self.selected_face
        draw_cube(cube, img, highlight_face)

        add_text(img, 'Press "q" to quit', (img.shape[1] - 120, img.shape[0] - TILE))

        if self.state == State.IDLE:
            add_text(img, '"c" -> Calibrate color', (TILE, TILE))
            add_text(img, '"s" -> Scan cube faces', (TILE, TILE * 2))
        elif self.state == State.COLOR_CALIBRATE:
            add_text(img, f'Calibrating: {FACE_LABELS[self.color_state]}', (img.shape[1] - 160, TILE))
            add_text(img, '"ESC" -> Back', (TILE, TILE))
            add_text(img, '"SPACE" -> Set', (TILE, TILE * 2))
            add_text(img, 'Click a cube face to select', (TILE, TILE * 3))
        elif self.state == State.SCAN:
            if self.selected_face is None:
                add_text(img, 'Scanning cube', (img.shape[1] - 110, TILE))
                add_text(img, 'Click a face to edit stickers', (TILE, TILE * 3))
            else:
                add_text(img, 'Editing face — click sticker to cycle', (img.shape[1] - 210, TILE))
                draw_big_face(cube, self.selected_face, img)
            add_text(img, '"ESC" -> Back', (TILE, TILE))
            add_text(img, f'Faces scanned: {cube.scanned_faces()}/6', (TILE, TILE * 2))


import cv2
from enum import Enum

from src.constants import TILE, FACES, FACE_LABELS, FACE_POS, KEY_ESC
from src.cube import Cube
from src.vision import (
    get_contours, get_avg_color, find_face_contours, sample_face_from_contours,
    add_text, draw_cube, draw_big_face, face_origin, big_face_rect,
)


class State(Enum):
    IDLE = 1
    COLOR_CALIBRATE = 2
    SCAN = 3


class App:
    def __init__(self):
        self.state = State.IDLE
        self.cube = Cube()
        self.calibrate_face = FACES[0]
        self._mouse_x = -1
        self._mouse_y = -1
        self._mouse_click = False
        self.selected_face = None
        self.solution = None

    def run(self):
        video = cv2.VideoCapture(0)
        cv2.namedWindow('output')
        cv2.setMouseCallback('output', self.mouse_callback)

        while True:
            ret, frame = video.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            key = cv2.waitKeyEx(1)
            if not self.handle(key, frame):
                break

            self.draw_ui(frame)
            cv2.imshow('output', frame)

        video.release()
        cv2.destroyAllWindows()

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._mouse_x = x
            self._mouse_y = y
            self._mouse_click = True

    def handle(self, key, img):
        if key == ord('q'):
            return False

        match self.state:
            case State.IDLE:
                if key == ord('c'):
                    self.state = State.COLOR_CALIBRATE
                    self.cube.set_new_cube()
                    self.solution = None
                elif key == ord('s'):
                    self.selected_face = None
                    self.state = State.SCAN
                    self.solution = None
                elif key == ord('x'):
                    try:
                        self.solution = self.cube.solve()
                    except ValueError:
                        self.solution = 'Cube not solvable'
            case State.COLOR_CALIBRATE:
                self.handle_color_calibration(key, img)
            case State.SCAN:
                self.handle_scan(key, img)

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
                print(f'Calibrated {FACE_LABELS[self.calibrate_face]}: {col}')
                Cube.set_color(self.calibrate_face, col)

    def handle_scan(self, key, img):
        if key == KEY_ESC:
            self.selected_face = None
            self.cube.align_faces()
            self.state = State.IDLE
            return

        if key == ord('c'):
            self.cube.clear_cube()
            self.selected_face = None
            return

        if self._mouse_click:
            self._process_scan_click(img)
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
        if face[4] == '.':
            add_text(img, 'Center color unstable; hold face steady', (TILE, TILE * 4))
            return

        self.cube.add_face(face)
        print(f'Scanned face: {face}')

    def _face_from_pos(self, img, x, y):
        for face in FACE_POS:
            fx, fy = face_origin(img, face)
            if fx <= x <= fx + 3 * TILE and fy <= y <= fy + 3 * TILE:
                return face
        return None

    def _process_calibrate_click(self, img):
        face = self._face_from_pos(img, self._mouse_x, self._mouse_y)
        if face is not None:
            self.calibrate_face = face

    def _process_scan_click(self, img):
        x, y = self._mouse_x, self._mouse_y

        face = self._face_from_pos(img, x, y)
        if face is not None:
            self.selected_face = face if self.selected_face != face else None
            return

        if self.selected_face is None:
            return

        fx, fy, size = big_face_rect(img)
        cell = TILE * 2
        if fx <= x < fx + size and fy <= y < fy + size:
            i = int((y - fy) // cell)
            j = int((x - fx) // cell)
            self.cube.cycle_sticker(self.selected_face, i, j)
            return

        self.selected_face = None

    def draw_ui(self, img):
        highlight_face = None
        if self.state == State.COLOR_CALIBRATE:
            highlight_face = self.calibrate_face
        elif self.state == State.SCAN and self.selected_face is not None:
            highlight_face = self.selected_face
        draw_cube(self.cube, img, highlight_face)

        add_text(img, 'Press "q" to quit', (img.shape[1] - 120, img.shape[0] - TILE))

        if self.state == State.IDLE:
            add_text(img, '"c" -> Calibrate color', (TILE, TILE))
            add_text(img, '"s" -> Scan cube faces', (TILE, TILE * 2))
            add_text(img, '"x" -> Solve', (TILE, TILE * 3))
            if self.solution:
                scale = 0.8
                (w, h), _ = cv2.getTextSize(self.solution, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
                while w > img.shape[1] - 20 and scale > 0.4:
                    scale -= 0.05
                    (w, h), _ = cv2.getTextSize(self.solution, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
                add_text(img, self.solution, ((img.shape[1] - w) // 2, (img.shape[0] + h) // 2), scale, 2)
        elif self.state == State.COLOR_CALIBRATE:
            add_text(img, f'Calibrating: {FACE_LABELS[self.calibrate_face]}', (img.shape[1] - 160, TILE))
            add_text(img, '"ESC" -> Back', (TILE, TILE))
            add_text(img, '"SPACE" -> Set', (TILE, TILE * 2))
            add_text(img, 'Click a cube face to select', (TILE, TILE * 3))
        elif self.state == State.SCAN:
            if self.selected_face is None:
                add_text(img, 'Scanning cube', (img.shape[1] - 110, TILE))
                add_text(img, 'Click a face to edit stickers', (TILE, TILE * 3))
            else:
                add_text(img, 'Editing face — click sticker to cycle', (img.shape[1] - 210, TILE))
                draw_big_face(self.cube, self.selected_face, img)
            add_text(img, '"ESC" -> Back', (TILE, TILE))
            add_text(img, '"c" -> Clear cube', (TILE, TILE * 2))
            if not self.cube.has_valid_orientation():
                add_text(img, 'Cube not correct', (TILE, TILE * 5))

import cv2
from enum import Enum

from src.constants import TILE, COLOR_LABELS
from src.cube import Cube
from src.vision import get_contours, get_avg_color, add_text


class State(Enum):
    IDLE = 1
    COLOR_CALIBRATE = 2
    SCAN = 3


class Controller:
    def __init__(self):
        self.state = State.IDLE
        self.color_state = 0

    def handle(self, key, img):
        if key == ord('q'):
            return False

        match self.state:
            case State.IDLE:
                if key == ord('c'):
                    self.state = State.COLOR_CALIBRATE
            case State.COLOR_CALIBRATE:
                self.handle_color_calibration(key, img)

        return True

    def handle_color_calibration(self, key, img):
        contours_list = get_contours(img)
        for c in contours_list:
            cv2.drawContours(img, [c[0]], -1, (0, 255, 0), 2)

        col = get_avg_color(img, contours_list)

        if key == ord(' '):
            if col is not None:
                print(f'Calibrated {COLOR_LABELS[self.color_state]}: {col}')
                Cube.set_color(COLOR_LABELS[self.color_state][0], col)
        elif key == 2424832:  # left arrow
            self.color_state = (6 + self.color_state - 1) % 6
        elif key == 2555904:  # right arrow
            self.color_state = (self.color_state + 1) % 6
        elif key == ord('c'):
            self.state = State.IDLE

    def draw_ui(self, img):
        if self.state == State.IDLE:
            add_text(img, '"c" -> Calibrate', (TILE, TILE))
        elif self.state == State.COLOR_CALIBRATE:
            add_text(img, f'Calibrating: ({COLOR_LABELS[self.color_state]})', (img.shape[1] - 150, TILE))
            add_text(img, '"c" -> Back', (TILE, TILE))
            add_text(img, '"SPACE" -> Set', (TILE, TILE * 2))
            add_text(img, 'LEFT/RIGHT -> Switch color', (TILE, TILE * 3))


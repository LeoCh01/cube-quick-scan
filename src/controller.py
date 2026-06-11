import cv2
from enum import Enum

from src.cube import Cube
from src.vision import get_contours, get_avg_color


COLOR_LABELS = [
    'ORANGE',
    'GREEN',
    'RED',
    'BLUE',
    'WHITE',
    'YELLOW',
]

class State(Enum):
    IDLE = 1
    COLOR_CALIBRATE = 2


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
        cv2.putText(img, f'Calibrating {COLOR_LABELS[self.color_state]}', (25, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255))
        contours_list = get_contours(img)
        for c in contours_list:
            cv2.drawContours(img, [c[0]], -1, (0, 255, 0), 2)

        col = get_avg_color(img, contours_list)

        if key == ord(' '):
            if col is not None:
                print(f'Calibrated {COLOR_LABELS[self.color_state]}: {col}')
                Cube.set_color(COLOR_LABELS[self.color_state][0], col)
            self.color_state = (self.color_state + 1) % 6
        elif key == ord('c'):
            self.state = State.IDLE

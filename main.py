import cv2

from src.constants import FACE_LIST
from src.controller import Controller, State
from src.cube import Cube
from src.vision import draw_cube

if __name__ == '__main__':
    video = cv2.VideoCapture(0)
    controller = Controller()
    cube = Cube()

    while True:
        ret, frame = video.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        key = cv2.waitKeyEx(1)
        if not controller.handle(key, frame, cube):
            break

        highlight_face = FACE_LIST[controller.color_state][1] if controller.state == State.COLOR_CALIBRATE else None
        draw_cube(cube, frame, highlight_face)
        controller.draw_ui(frame, cube)
        cv2.imshow('output2', frame)

    video.release()
    cv2.destroyAllWindows()

import cv2

from src.constants import FACE_LIST
from src.controller import Controller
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
        if not controller.handle(key, frame):
            break

        draw_cube(cube, frame, FACE_LIST[controller.color_state][1])
        controller.draw_ui(frame)
        cv2.imshow('output2', frame)

    video.release()
    cv2.destroyAllWindows()

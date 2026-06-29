import cv2

from src.controller import Controller
from src.cube import Cube

if __name__ == '__main__':
    video = cv2.VideoCapture(0)
    controller = Controller()
    cube = Cube()

    cv2.namedWindow('output')
    cv2.setMouseCallback('output', controller.mouse_callback)

    while True:
        ret, frame = video.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        key = cv2.waitKeyEx(1)
        if not controller.handle(key, frame, cube):
            break

        controller.draw_ui(frame, cube)
        cv2.imshow('output', frame)

    video.release()
    cv2.destroyAllWindows()

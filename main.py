import cv2
import numpy as np

video = cv2.VideoCapture(0)
bg_sub = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=20)

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blur, 20, 50)

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(canny, kernel, iterations=3)

    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # filter
    for c in contours:
        if cv2.contourArea(c) < 200:
            continue
        p = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.1 * p, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            cv2.drawContours(frame, [approx], -1, (0, 255, 0), 2)

    cv2.imshow('output1', canny)
    cv2.imshow('output2', frame)
    cv2.imshow('output3', dilated)

    if cv2.waitKey(1) == ord('q'):
        break

video.release()
cv2.destroyAllWindows()

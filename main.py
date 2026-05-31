import cv2
import numpy as np


def saturate(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.add(s, 20)
    s = cv2.min(s, 100)
    hsv = cv2.merge((h, s, v))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def nearest_n_center(points, n, tol=1e-9, max_iter=1000):
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    nearest_idx = None

    for _ in range(max_iter):
        dists = np.linalg.norm(points - center, axis=1)
        nearest_idx = np.argpartition(dists, n - 1)[:n]
        new_center = points[nearest_idx].mean(axis=0)

        if np.linalg.norm(new_center - center) <= tol:
            return new_center, nearest_idx

        center = new_center

    return center, nearest_idx


def find_cube(data):
    if len(data) == 0:
        return

    points, centers = zip(*data)
    colors = []

    # get avg color of each contour
    for i in range(len(data)):
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [points[i]], -1, 255, -1)
        mean_color = cv2.mean(frame, mask=mask)
        colors.append(mean_color)

    # remove outliers
    if len(centers) >= 3:
        centroid, _ = nearest_n_center(colors, 3)
        colors = [c for c in colors if np.linalg.norm(np.array(c) - centroid) < 20]

    cv2.putText(original, f'{len(colors)}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0))
    for i in range(len(colors)):
        cv2.circle(original, (25 + i * 25 + 25, 25), 10, colors[i], -1)


video = cv2.VideoCapture(0)
bg_sub = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=20)

while True:
    ret, frame = video.read()
    if not ret:
        break

    kernel = np.array([
        [0, -1, 0],
        [-1, 6, -1],
        [0, -1, 0]
    ])

    frame = cv2.flip(frame, 1)
    original = frame.copy()
    frame = saturate(frame)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharp = cv2.filter2D(src=gray, ddepth=-1, kernel=kernel)
    # blur = cv2.GaussianBlur(adaptive_img, (3, 3), 5)
    canny = cv2.Canny(sharp, 150, 80, apertureSize=3)

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(canny, kernel, iterations=3)

    contours, hierarchy = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours_list = []

    # filter
    for c in contours:
        if cv2.contourArea(c) < 300:
            continue
        p = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.1 * p, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = float(w) / h
            if 0.8 <= aspect_ratio <= 1.2:
                cv2.drawContours(original, [approx], -1, (0, 255, 0), 2)
                contours_list.append([approx, (x + w // 2, y + h // 2)])

    if contours_list:
        find_cube(contours_list)

    cv2.imshow('output2', original)
    cv2.imshow('output3', dilated)
    cv2.imshow('output4', canny)
    # cv2.imshow('output5', thresh)

    if cv2.waitKey(1) == ord('q'):
        break

video.release()
cv2.destroyAllWindows()

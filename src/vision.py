import cv2
import numpy as np

from src.constants import TILE, COLOR_DEVIATION, COLOR_SELECT_COUNT, DEBUG
from src.cube import Cube


def add_text(img, text, position):
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 0, 0))


def saturate_image(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.add(s, 20)
    s = cv2.min(s, 150)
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


def get_avg_color(img, data):
    if not data:
        return None

    points, centers = zip(*data)
    colors = []

    for contour, center in zip(points, centers):
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = center
        r = int(min(w, h) * 0.25)
        x1 = max(0, cx - r)
        y1 = max(0, cy - r)
        x2 = min(img.shape[1], cx + r)
        y2 = min(img.shape[0], cy + r)

        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        mean_color = roi.mean(axis=(0, 1))
        colors.append(mean_color)

    if len(colors) < COLOR_SELECT_COUNT:
        return None

    centroid, _ = nearest_n_center(colors, COLOR_SELECT_COUNT)
    keep = [i for i, c in enumerate(colors) if np.linalg.norm(c - centroid) < COLOR_DEVIATION]

    add_text(img, f'{len(keep)}', (TILE, img.shape[0] - TILE * 12))

    for i in keep:
        cv2.circle(img, [TILE + 10 * i, img.shape[0] - TILE * 11], 5, colors[i], -1)

    return centroid[:3]


def get_contours(img, config):
    kernel_sharpen = np.array([
        [0, -1, 0],
        [-1, 6, -1],
        [0, -1, 0],
    ])
    kernel_dilate = np.ones((3, 3), np.uint8)

    sat = saturate_image(img)
    gray = cv2.cvtColor(sat, cv2.COLOR_BGR2GRAY)
    # sharp = cv2.filter2D(src=gray, ddepth=-1, kernel=kernel_sharpen)
    blur = cv2.GaussianBlur(gray, (3, 3), 3)
    canny = cv2.Canny(blur, config['canny_t1'], config['canny_t2'], apertureSize=3)
    dilated = cv2.dilate(canny, kernel_dilate, iterations=config['dilate_iter'])

    if DEBUG:
        cv2.imshow('dilated', dilated)

    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours_list = []

    for c in contours:
        if cv2.contourArea(c) < 300:
            continue
        p = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.1 * p, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            x, y, w, h = cv2.boundingRect(approx)
            if 0.8 <= float(w) / h <= 1.2:
                contours_list.append([approx, (x + w // 2, y + h // 2)])

    return contours_list


def draw_cube(cube, img, highlight_face=None):
    face_pos = {
        'L': (1, 0),
        'F': (1, 1),
        'R': (1, 2),
        'B': (1, 3),
        'U': (0, 1),
        'D': (2, 1),
    }

    for face, grid in cube.cube.items():
        face_row, face_col = face_pos[face]

        face_x = face_col * 3 * TILE + TILE
        face_y = img.shape[0] - 10 * TILE + face_row * 3 * TILE

        for i in range(3):
            for j in range(3):
                c = grid[i][j]

                if c == '.':
                    continue

                color = Cube.colors.get(c, (0, 0, 0))

                x1 = face_x + j * TILE
                y1 = face_y + i * TILE
                x2 = x1 + TILE
                y2 = y1 + TILE

                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), 1)

    if highlight_face:
        hfp = face_pos.get(highlight_face)
        face_row, face_col = hfp
        face_x = face_col * 3 * TILE + TILE
        face_y = img.shape[0] - 10 * TILE + face_row * 3 * TILE
        cv2.rectangle(img, (face_x, face_y), (face_x + 3 * TILE, face_y + 3 * TILE), (255, 255, 255), 2)

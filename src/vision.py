import cv2
import numpy as np

from src.constants import TILE, COLOR_DEVIATION, COLOR_SELECT_COUNT, DEBUG, CANNY_T1, CANNY_T2, DILATE_ITER, FACE_KEY2, FACE_POS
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
    keep = [c for c in colors if np.linalg.norm(c - centroid) < COLOR_DEVIATION]

    add_text(img, f'{len(keep)}', (TILE, img.shape[0] - TILE * 12))

    for i, c in enumerate(keep):
        cv2.circle(img, [TILE + 10 * i, img.shape[0] - TILE * 11], 5, c, -1)

    return centroid[:3]


def _sample_contour_color(img, contour):
    x, y, w, h = cv2.boundingRect(contour)
    cx = x + w // 2
    cy = y + h // 2
    r = int(min(w, h) * 0.25)
    x1 = max(0, cx - r)
    y1 = max(0, cy - r)
    x2 = min(img.shape[1], cx + r)
    y2 = min(img.shape[0], cy + r)

    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    return roi.mean(axis=(0, 1))


def _order_points(points):
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def _cluster_contours(contours):
    if not contours:
        return []

    items = []
    for contour, center in contours:
        x, y, w, h = cv2.boundingRect(contour)
        items.append({
            'contour': contour,
            'center': np.array(center, dtype=np.float32),
            'size': float(max(w, h)),
            'area': float(cv2.contourArea(contour)),
        })

    if not items:
        return []

    size = float(np.median([item['size'] for item in items]))
    threshold = size * 1.6

    remaining = set(range(len(items)))
    clusters = []

    while remaining:
        start = remaining.pop()
        stack = [start]
        cluster = [start]

        while stack:
            idx = stack.pop()
            current = items[idx]['center']
            neighbors = []

            for other in list(remaining):
                if np.linalg.norm(current - items[other]['center']) <= threshold:
                    neighbors.append(other)
                    remaining.remove(other)

            stack.extend(neighbors)
            cluster.extend(neighbors)

        clusters.append([items[i] for i in cluster])

    return clusters


def find_face_contours(contours):
    best_cluster = None
    best_score = None

    for cluster in _cluster_contours(contours):
        if len(cluster) != 9:
            continue

        centers = np.array([item['center'] for item in cluster], dtype=np.float32)
        rect = cv2.minAreaRect(centers)
        box = cv2.boxPoints(rect)
        ordered = _order_points(box)

        top_left, top_right, bottom_right, bottom_left = ordered
        x_axis = top_right - top_left
        y_axis = bottom_left - top_left
        x_len = np.linalg.norm(x_axis)
        y_len = np.linalg.norm(y_axis)

        if x_len == 0 or y_len == 0:
            continue

        grid = [[None for _ in range(3)] for _ in range(3)]
        valid = True

        for item in cluster:
            delta = item['center'] - top_left
            u = float(np.dot(delta, x_axis) / (x_len * x_len))
            v = float(np.dot(delta, y_axis) / (y_len * y_len))

            if u < -0.35 or u > 1.35 or v < -0.35 or v > 1.35:
                valid = False
                break

            col = int(np.argmin([abs(u - 1 / 6), abs(u - 1 / 2), abs(u - 5 / 6)]))
            row = int(np.argmin([abs(v - 1 / 6), abs(v - 1 / 2), abs(v - 5 / 6)]))

            if grid[row][col] is not None:
                valid = False
                break

            grid[row][col] = item

        if not valid or any(cell is None for row in grid for cell in row):
            continue

        cluster_center = centers.mean(axis=0)
        center_dist = float(np.linalg.norm(grid[1][1]['center'] - cluster_center))
        min_dist = min(float(np.linalg.norm(item['center'] - cluster_center)) for item in cluster)
        sticker_size = float(np.median([item['size'] for item in cluster]))

        # center check
        if center_dist > min_dist + sticker_size * 0.35:
            continue

        width = float(rect[1][0])
        height = float(rect[1][1])
        score = abs(width - height)

        if best_score is None or score < best_score:
            best_cluster = grid
            best_score = score

    return best_cluster


def sample_face_from_contours(img, face_grid):
    face = []

    for row in face_grid:
        for item in row:
            color = _sample_contour_color(img, item['contour'])
            if color is None:
                face.append('.')
                continue

            label = Cube.get_approx_color(color)
            face.append(label)

    return ''.join(face)


def get_contours(img):
    kernel_dilate = np.ones((3, 3), np.uint8)

    sat = saturate_image(img)
    gray = cv2.cvtColor(sat, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 3)
    canny = cv2.Canny(blur, CANNY_T1, CANNY_T2, apertureSize=3)
    dilated = cv2.dilate(canny, kernel_dilate, iterations=DILATE_ITER)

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
    for face, grid in cube.cube.items():
        face_row, face_col = FACE_POS[face]

        face_x = face_col * 3 * TILE + TILE
        face_y = img.shape[0] - 10 * TILE + face_row * 3 * TILE

        for i in range(3):
            for j in range(3):
                c = grid[i][j]

                x1 = face_x + j * TILE
                y1 = face_y + i * TILE
                x2 = x1 + TILE
                y2 = y1 + TILE

                if c != '.':
                    color = Cube.colors.get(c, (0, 0, 0))
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), 1)

        cv2.rectangle(img, (face_x, face_y), (face_x + 3 * TILE, face_y + 3 * TILE), (80, 80, 80), 2)

    if highlight_face:
        face_row, face_col = FACE_POS[highlight_face]
        face_x = face_col * 3 * TILE + TILE
        face_y = img.shape[0] - 10 * TILE + face_row * 3 * TILE
        cv2.rectangle(img, (face_x, face_y), (face_x + 3 * TILE, face_y + 3 * TILE), (255, 255, 255), 2)


def draw_big_face(cube, face, img):
    h, w = img.shape[:2]
    grid = cube.cube[face]
    x_offset = w - 5 * TILE * 2
    y_offset = h // 2 - 3 * TILE * 2 // 2

    for i in range(3):
        for j in range(3):
            c = grid[i][j]
            x1 = x_offset + j * TILE * 2
            y1 = y_offset + i * TILE * 2
            x2 = x1 + TILE * 2
            y2 = y1 + TILE * 2

            if c != '.':
                color = Cube.colors.get(c, (0, 0, 0))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), 1)

    cv2.rectangle(img, (x_offset, y_offset), (x_offset + 3 * TILE * 2, y_offset + 3 * TILE * 2), (255, 255, 255), 2)
    label = FACE_KEY2.get(face, face)
    add_text(img, f'{label} ({face})', (x_offset, y_offset - TILE))

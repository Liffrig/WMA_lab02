import cv2
import numpy as np
import os

PICTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pictures")
RESULTS_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

TRAY_MARGIN = 0  # px – przesunięcie linii Hougha do wewnątrz tacy


def detect_tray(img):
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([5, 100, 80]), np.array([25, 255, 255]))
    k    = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)

    # podłoga tacy = piksele > 15 px od krawędzi pomarańczowego obszaru
    dist  = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    inner = np.uint8(dist > 15) * 255

    contours, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    tray_cnt     = max(contours, key=cv2.contourArea)
    fallback_box = np.int32(cv2.boxPoints(cv2.minAreaRect(tray_cnt)))

    # ROI dla HoughLinesP
    x, y, w, h = cv2.boundingRect(tray_cnt)
    pad = 15
    x0 = max(0, x - pad);          y0 = max(0, y - pad)
    x1 = min(img.shape[1], x+w+pad); y1 = min(img.shape[0], y+h+pad)

    edges     = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 1), 40, 120)
    lines_raw = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60, minLineLength=50, maxLineGap=30)

    if lines_raw is None:
        return fallback_box, None

    vis_lines = [(l[0][0]+x0, l[0][1]+y0, l[0][2]+x0, l[0][3]+y0) for l in lines_raw]

    horizontal, vertical = [], []
    for lx1, ly1, lx2, ly2 in vis_lines:
        angle = abs(np.degrees(np.arctan2(ly2-ly1, lx2-lx1)))
        if angle < 15 or angle > 165:
            horizontal.append((lx1, ly1, lx2, ly2))
        elif 75 < angle < 105:
            vertical.append((lx1, ly1, lx2, ly2))

    if not horizontal or not vertical:
        return fallback_box, vis_lines

    mid_y = lambda l: (l[1]+l[3]) / 2
    mid_x = lambda l: (l[0]+l[2]) / 2

    def shift(line, dx, dy):
        a, b, c, d = line
        return (a+dx, b+dy, c+dx, d+dy)

    top_s    = shift(min(horizontal, key=mid_y),  0,            TRAY_MARGIN)
    bottom_s = shift(max(horizontal, key=mid_y),  0,           -TRAY_MARGIN)
    left_s   = shift(min(vertical,   key=mid_x),  TRAY_MARGIN,  0)
    right_s  = shift(max(vertical,   key=mid_x), -TRAY_MARGIN,  0)

    def intersect(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        da  = (ax1-ax2, ay1-ay2)
        db  = (bx1-bx2, by1-by2)
        det = da[0]*db[1] - da[1]*db[0]
        if abs(det) < 1e-6:
            return None
        t = ((ax1-bx1)*db[1] - (ay1-by1)*db[0]) / det
        return int(ax1 - t*da[0]), int(ay1 - t*da[1])

    corners = [
        intersect(top_s, left_s),
        intersect(top_s, right_s),
        intersect(bottom_s, right_s),
        intersect(bottom_s, left_s),
    ]
    if any(c is None for c in corners):
        return fallback_box, vis_lines

    hough_box = np.array(corners, dtype=np.int32)

    # użyj hough_box tylko jeśli jest blisko fallback_box (tolerancja 60 px)
    fb  = fallback_box
    tol = 60
    if (abs(int(hough_box[:,0].min()) - int(fb[:,0].min())) < tol and
            abs(int(hough_box[:,0].max()) - int(fb[:,0].max())) < tol and
            abs(int(hough_box[:,1].min()) - int(fb[:,1].min())) < tol and
            abs(int(hough_box[:,1].max()) - int(fb[:,1].max())) < tol):
        return hough_box, vis_lines

    return fallback_box, vis_lines


def detect_coins(img):
    blur    = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 9), 2)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=40,
                               param1=60, param2=28, minRadius=15, maxRadius=80)
    if circles is None:
        return []

    hsv    = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    result = []
    for cx, cy, r in np.round(circles[0]).astype(int):
        roi = hsv[max(0, cy-12):cy+12, max(0, cx-12):cx+12]
        if roi.size == 0:
            continue
        h, s, _ = roi.mean(axis=(0, 1))
        if 5 < h < 25 and s > 195:  # artefakt tacy, nie moneta
            continue
        result.append((cx, cy, r))
    return result


def classify_coins(circles):
    if not circles:
        return []

    sorted_r = sorted(c[2] for c in circles)
    n        = len(sorted_r)
    max_big  = max(n // 3, 1)

    threshold = None
    for i in range(n - 1):
        if sorted_r[i+1] - sorted_r[i] >= 2 and (n - i - 1) <= max_big:
            threshold = (sorted_r[i] + sorted_r[i+1]) / 2.0
            break

    if threshold is None:
        gaps      = [sorted_r[i+1] - sorted_r[i] for i in range(n-1)]
        idx       = int(np.argmax(gaps))
        threshold = (sorted_r[idx] + sorted_r[idx+1]) / 2.0

    return [
        (cx, cy, r, "5zl", 5.00) if r > threshold else (cx, cy, r, "5gr", 0.05)
        for cx, cy, r in circles
    ]


def coin_on_tray(cx, cy, r, tray_box):
    if tray_box is None:
        return False
    return cv2.pointPolygonTest(tray_box.astype(np.float32), (float(cx), float(cy)), True) >= r


def process_image(img_path, save_result=True, show=True):
    img = cv2.imread(img_path)
    if img is None:
        print(f"[BŁĄD] Nie można wczytać: {img_path}")
        return None

    name = os.path.basename(img_path)
    out  = img.copy()

    tray_box, vis_lines = detect_tray(img)

    if vis_lines:
        for lx1, ly1, lx2, ly2 in vis_lines:
            cv2.line(out, (lx1, ly1), (lx2, ly2), (255, 80, 255), 1)

    if tray_box is not None:
        cv2.drawContours(out, [tray_box], 0, (0, 220, 0), 3)
        tx, ty = int(tray_box[:, 0].min()), int(tray_box[:, 1].min())
        cv2.putText(out, "TACA", (tx, ty - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)

    COLORS = {
        ("5gr", True):  (120, 255, 120),
        ("5zl", True):  (0,   160,   0),
        ("5gr", False): (120, 120, 255),
        ("5zl", False): (0,     0, 180),
    }

    on_tray, off_tray = [], []
    for cx, cy, r, ctype, cval in classify_coins(detect_coins(img)):
        on = coin_on_tray(cx, cy, r, tray_box)
        (on_tray if on else off_tray).append((cx, cy, r, ctype, cval))
        color = COLORS[(ctype, on)]
        cv2.circle(out, (cx, cy), r, color, 2)
        cv2.circle(out, (cx, cy), 3, color, -1)

    val_on  = sum(c[4] for c in on_tray)
    val_off = sum(c[4] for c in off_tray)

    cv2.putText(out, f"Na tacy:   {len(on_tray):2d} monet = {val_on:.2f} zl",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 255, 0),  2)
    cv2.putText(out, f"Poza taca: {len(off_tray):2d} monet = {val_off:.2f} zl",
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 60, 255), 2)

    sep = "=" * 46
    print(f"\n{sep}\n  {name}\n{sep}")
    print(f"  Na tacy   : {len(on_tray):2d} monet = {val_on:6.2f} zl")
    for c in sorted(on_tray,  key=lambda x: x[3]):
        print(f"    • {c[3]}  r={c[2]}px  ({c[0]}, {c[1]})")
    print(f"  Poza tacą : {len(off_tray):2d} monet = {val_off:6.2f} zl")
    for c in sorted(off_tray, key=lambda x: x[3]):
        print(f"    • {c[3]}  r={c[2]}px  ({c[0]}, {c[1]})")

    if save_result:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(RESULTS_DIR, name), out)

    if show:
        cv2.imshow(name, out)

    return out


def main():
    images = sorted(f for f in os.listdir(PICTURES_DIR)
                    if f.lower().startswith("tray") and f.lower().endswith(".jpg"))

    frames = [process_image(os.path.join(PICTURES_DIR, f), show=False) for f in images]
    print(f"\nWyniki zapisane w: {RESULTS_DIR}/")

    window = "LAB2"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    idx = 0
    while True:
        cv2.setWindowTitle(window, f"LAB2 – {images[idx]}  [{idx+1}/{len(images)}]  (j/l – nawigacja, q – wyjście)")
        cv2.imshow(window, frames[idx])
        key = cv2.waitKey(0) & 0xFF
        if   key == ord('l'):         idx = (idx + 1) % len(images)
        elif key == ord('j'):         idx = (idx - 1) % len(images)
        elif key in (ord('q'), 27):   break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
"""Mark the box around the corner in one picture and save it to roi.json.

    python pick_roi.py pictures/01_before.png

1. Drag a box around the film corner with some margin, press ENTER.
2. Click exactly on the corner of the sheet, then press any key.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# ======== 读图 ======== #

def imread(path):
    # cv2.imread 在含非 ASCII 字符的 Windows 路径下会读取失败，
    # 所以先用 numpy 按字节读出文件，再交给 cv2.imdecode 解码。
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    except (OSError, cv2.error):
        # 文件不存在、路径打错、文件损坏：返回 None，由调用处给出中文提示，而不是一段英文报错。
        return None

# ======== 标框并保存 ======== #

def main():
    # 个别电脑的命令行窗口编码显示不了某些字符：显示成问号，也不能让程序因此中断。
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    img = imread(sys.argv[1])
    if img is None:
        sys.exit(f"读不了这张图：{sys.argv[1]}")
    if img.dtype != np.uint8:
        img = (img / 256).astype(np.uint8) if img.dtype == np.uint16 else img.astype(np.uint8)
    H, W = img.shape[:2]
    # 只是为了在屏幕上显示才缩小；保存时坐标会除以 s，换算回整图坐标（像素）。
    s = min(1.0, 1400 / W, 850 / H)
    view = cv2.resize(img, (int(W * s), int(H * s))) if s < 1 else img.copy()
    if view.ndim == 2:
        view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)

    # *** 窗口标题只能用英文：OpenCV 在 Windows 上显示中文标题会乱码，操作说明打印在命令行里 ***
    print("第 1 步：在弹出的窗口里用鼠标拖一个框，把膜角框住（四周留些余量），然后按回车。")
    x, y, w, h = cv2.selectROI("1) drag box, ENTER", view, showCrosshair=True)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        sys.exit("没有画框，未保存")

    pt = []
    print("第 2 步：点一下参考点（会出现红点，可以重点），然后按任意键。")
    print("        照片里有吸嘴（吸了之后的照片）：点吸嘴的尖端；没有吸嘴：点料片的角尖。")
    win = "2) click the corner point, then any key"
    cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 1)

    def on_mouse(ev, mx, my, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pt[:] = [mx, my]
            v = view.copy()
            cv2.circle(v, (mx, my), 4, (0, 0, 255), -1)
            cv2.imshow(win, v)

    cv2.imshow(win, view)
    cv2.setMouseCallback(win, on_mouse)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    if not pt:
        sys.exit("没有点角点，未保存")

    roi = {
        "x": int(round(x / s)), "y": int(round(y / s)),
        "w": int(round(w / s)), "h": int(round(h / s)),
        "corner_x": round(pt[0] / s, 1), "corner_y": round(pt[1] / s, 1),
        "image_w": W, "image_h": H, "channels": 1 if img.ndim == 2 else img.shape[2],
    }
    out = Path(sys.argv[1]).resolve().parent / "roi.json"
    out.write_text(json.dumps(roi, indent=2), encoding="utf-8")
    print("已保存：", out)
    print(json.dumps(roi))


if __name__ == "__main__":
    main()

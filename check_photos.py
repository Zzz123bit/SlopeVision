"""现场照片检查：每拍完一期就运行一次，当场决定要不要补拍。

用法（PowerShell）：
  python check_photos.py 照片文件夹 --layout layout.json          # 快速检查，约 10 到 30 秒
  python check_photos.py 照片文件夹 --layout layout.json --sfm    # 再跑一次 COLMAP，检查能否重建、尺度误差（约 1 到 3 分钟）
  python check_photos.py 试验根目录 --layout layout.json --all    # 检查根目录下的每个时相文件夹

检查项：照片数量、分辨率是否一致、模糊、过暗过曝、标志点检出、每个标志被几张照片看到、
相邻照片的特征匹配（重叠是否够）、照片之间是否连成一片；--sfm 时还检查 COLMAP 注册数、
重投影误差、可用于稠密匹配的图像对数量、标志点尺度误差。
结论：通过 / 警告 / 不合格。不合格必须补拍；警告建议补拍。
"""
import argparse, glob, json, os, sys, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slopevision import recon, align   # noqa: E402

EXT = (".jpg", ".jpeg", ".png")
MIN_PHOTOS, GOOD_PHOTOS = 10, 20
MIN_MARKERS_PER_PHOTO = 3
MIN_VIEWS_PER_MARKER = 3
MIN_INLIERS = 60                 # 特征匹配内点数，低于此值认为两张照片没有可靠重叠


class Report:
    def __init__(self):
        self.items = []

    def add(self, level, msg, fix=None):
        self.items.append((level, msg, fix))

    def verdict(self):
        lv = [i[0] for i in self.items]
        return "不合格" if "FAIL" in lv else "警告" if "WARN" in lv else "通过"

    def print(self, title):
        tag = {"OK": "[ 通过 ]", "WARN": "[ 警告 ]", "FAIL": "[不合格]", "INFO": "[ 信息 ]"}
        print(f"\n===== {title} =====")
        for level, msg, fix in self.items:
            print(f"{tag[level]} {msg}")
            if fix and level in ("WARN", "FAIL"):
                print(f"          建议：{fix}")
        print(f"----- 结论：{self.verdict()} -----")


def load_small(path, width=1200):
    img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        return None, None
    s = width / img.shape[1] if img.shape[1] > width else 1.0
    return img, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def check_folder(folder, layout, do_sfm=False, dict_name="DICT_4X4_50"):
    rep = Report()
    files = sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(EXT))
    names = [os.path.basename(f) for f in files]
    n = len(files)
    if n < MIN_PHOTOS:
        rep.add("FAIL", f"只有 {n} 张照片（至少 {MIN_PHOTOS} 张，建议 {GOOD_PHOTOS} 到 30 张）", "绕坡面补拍，每张横向移动约 10°")
    elif n < GOOD_PHOTOS:
        rep.add("WARN", f"{n} 张照片（建议 {GOOD_PHOTOS} 到 30 张）", "补拍几张，覆盖会更完整")
    else:
        rep.add("OK", f"{n} 张照片")
    if n == 0:
        return rep

    sizes, sharp, bright, clip, small, mk = [], [], [], [], [], []
    for f in files:
        img, sm = load_small(f)
        if img is None:
            rep.add("FAIL", f"{os.path.basename(f)} 无法读取", "删除或重拍这张")
            sizes.append(None); sharp.append(0); bright.append(0); clip.append(0); small.append(None); mk.append({})
            continue
        sizes.append(img.shape[:2])
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        sharp.append(cv2.Laplacian(g, cv2.CV_64F).var())
        bright.append(float(g.mean()))
        clip.append(float(((g < 5) | (g > 250)).mean()))
        small.append(g)
        mk.append(recon.detect_markers_fullres(f, dict_name)[0])

    # 分辨率
    uniq = {s for s in sizes if s}
    if len(uniq) > 1:
        rep.add("WARN", f"照片分辨率不一致：{sorted(uniq)}", "整期用同一台相机、同一设置，不要切换镜头或变焦")
    elif uniq:
        h, w = next(iter(uniq))
        rep.add("OK" if w >= 1600 else "WARN", f"分辨率 {w}×{h}", None if w >= 1600 else "用相机原生分辨率拍摄，不要用截图或压缩过的图")

    # 模糊：和本组中位数相比，内容不同时绝对值没有意义
    med = np.median([s for s in sharp if s > 0]) if any(sharp) else 0
    blurry = [names[i] for i, s in enumerate(sharp) if med > 0 and s < 0.35 * med]
    if blurry:
        rep.add("WARN", f"{len(blurry)} 张明显比其他照片模糊：{', '.join(blurry)}", "重拍这些，拍时保持手稳，或开连拍挑清晰的")
    else:
        rep.add("OK", "没有明显模糊的照片")

    # 曝光
    bad_exp = [f"{names[i]}（亮度 {b:.0f}，过暗/过曝像素 {c*100:.0f}%）" for i, (b, c) in enumerate(zip(bright, clip))
               if b < 45 or b > 215 or c > 0.08]
    if bad_exp:
        rep.add("WARN", f"{len(bad_exp)} 张曝光异常：{'; '.join(bad_exp)}", "锁定曝光，避免强光直射和反光，排干积水")
    else:
        rep.add("OK", "曝光正常")
    if np.ptp([b for b in bright if b > 0]) > 60:
        rep.add("WARN", f"照片之间亮度差别大（{min(bright):.0f} 到 {max(bright):.0f}）", "锁定曝光和白平衡，灯光不要变化")

    # 标志点
    layout_ids = set(int(k) for k in layout) if layout else None
    counts = [len(m) for m in mk]
    few = [names[i] for i, c in enumerate(counts) if c < MIN_MARKERS_PER_PHOTO]
    if len(few) > n / 2:
        rep.add("FAIL", f"{len(few)}/{n} 张照片里标志点少于 {MIN_MARKERS_PER_PHOTO} 个", "相机拉远一点或调整角度，让每张至少看到 3 个标志")
    elif few:
        rep.add("WARN", f"{len(few)} 张照片里标志点少于 {MIN_MARKERS_PER_PHOTO} 个：{', '.join(few)}", "这些照片仍可用于重建，但尽量让每张都看到 3 个以上标志")
    else:
        rep.add("OK", f"每张照片都检出 {MIN_MARKERS_PER_PHOTO} 个以上标志（{min(counts)} 到 {max(counts)} 个）")
    views = {}
    for m in mk:
        for i in m:
            views[i] = views.get(i, 0) + 1
    if layout_ids is not None:
        unknown = sorted(set(views) - layout_ids)
        if unknown:
            rep.add("WARN", f"检出了布局文件里没有的标志 ID：{unknown}", "检查 layout.json 是否漏填，或现场是否混入了别的标志")
        weak = sorted(i for i in layout_ids if views.get(i, 0) < MIN_VIEWS_PER_MARKER)
        usable = sorted(i for i in layout_ids if views.get(i, 0) >= MIN_VIEWS_PER_MARKER)
        line = "，".join(f"ID{i}:{views.get(i, 0)}张" for i in sorted(layout_ids))
        if len(usable) < 3:
            rep.add("FAIL", f"只有 {len(usable)} 个标志被 {MIN_VIEWS_PER_MARKER} 张以上照片看到（{line}）", "无法确定真实尺度。补拍能同时看到多个标志的照片")
        elif len(usable) < 4 or weak:
            rep.add("WARN", f"可用标志 {len(usable)} 个，看到次数偏少的：{weak}（{line}）",
                    "补拍朝向这些标志的照片；至少 4 个可用标志，尺度才有冗余校核")
        else:
            rep.add("OK", f"{len(usable)} 个标志都被 {MIN_VIEWS_PER_MARKER} 张以上照片看到（{line}）")

    # 重叠：两两特征匹配 + 基础矩阵 RANSAC 内点
    t = time.time()
    orb = cv2.ORB_create(4000)
    feats = [orb.detectAndCompute(g, None) if g is not None else (None, None) for g in small]
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    inl = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            (ka, da), (kb, db) = feats[i], feats[j]
            if da is None or db is None or len(ka) < 20 or len(kb) < 20:
                continue
            good = [m[0] for m in bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            if len(good) < 20:
                continue
            pa = np.float32([ka[m.queryIdx].pt for m in good]); pb = np.float32([kb[m.trainIdx].pt for m in good])
            _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 2.0, 0.999)
            inl[i, j] = inl[j, i] = int(mask.sum()) if mask is not None else 0
    best = inl.max(1)
    lonely = [names[i] for i in range(n) if best[i] < MIN_INLIERS]
    if lonely:
        rep.add("WARN" if len(lonely) <= 2 else "FAIL", f"{len(lonely)} 张照片和其他照片几乎没有可靠重叠：{', '.join(lonely)}",
                "相邻两张之间不要移动太多（约 10°），并保证土面在画面中占大部分")
    else:
        rep.add("OK", f"每张照片都和至少一张其他照片有可靠重叠（最少 {best.min()} 个匹配点）")
    # 连通性：照片能否连成一片
    adj = inl >= MIN_INLIERS
    seen, stack = {0}, [0]
    while stack:
        k = stack.pop()
        for j in np.flatnonzero(adj[k]):
            if j not in seen:
                seen.add(j); stack.append(j)
    if len(seen) < n:
        rep.add("FAIL", f"照片分成了互不相连的几组（最大的一组 {len(seen)}/{n} 张）", "在两组之间补拍过渡角度的照片")
    rep.add("INFO", f"特征匹配用时 {time.time()-t:.0f} 秒")

    if do_sfm:
        sfm_check(folder, layout, rep, n, dict_name)
    return rep


def sfm_check(folder, layout, rep, n, dict_name):
    try:
        import pycolmap  # noqa
    except ImportError:
        rep.add("WARN", "没装 pycolmap，跳过 COLMAP 检查", "pip install pycolmap")
        return
    from slopevision import recon_colmap
    t = time.time()
    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace", "check_sfm", os.path.basename(os.path.normpath(folder)))
    try:
        rec, uimg, reproj = recon_colmap._sfm(folder, work)
    except Exception as e:
        rep.add("FAIL", f"COLMAP 无法重建这组照片：{e}", "照片重叠或纹理不够，按上面的建议补拍")
        return
    ims = list(rec.images.values())
    lv = "OK" if len(ims) == n else "WARN" if len(ims) >= 0.8 * n else "FAIL"
    rep.add(lv, f"COLMAP 注册了 {len(ims)}/{n} 张照片，{rec.num_points3D()} 个稀疏点，重投影误差 {reproj:.2f} 像素（{time.time()-t:.0f} 秒）",
            "没注册上的照片和其他照片重叠不够，补拍过渡角度")
    if reproj > 1.5:
        rep.add("WARN", f"重投影误差 {reproj:.2f} 像素偏大", "检查是否有照片模糊、是否中途变焦或切换了镜头")
    axis = [im.cam_from_world().rotation.matrix().T @ np.array([0, 0, 1.0]) for im in ims]
    angs = [np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for i, a in enumerate(axis) for b in axis[i + 1:]]
    good = sum(5 <= x <= 20 for x in angs)
    lv = "OK" if good >= len(ims) else "WARN"
    rep.add(lv, f"视角差 5° 到 20° 的图像对有 {good} 对（COLMAP+SGBM 稠密匹配用这些对）",
            "每张横向移动约 10°，高度不变，可用的图像对会更多")
    if layout:
        mk, views = recon_colmap._triangulate_markers(rec, uimg, dict_name)
        try:
            _, info = align.align_to_board(np.zeros((1, 3)), mk, layout)
            r = info["rmse_mm"]
            lv = "OK" if r < 2 else "WARN" if r < 5 else "FAIL"
            rep.add(lv, f"标志点尺度校准误差 {r:.2f} mm（用了 {info['n_markers']} 个标志，最大 {info['max_mm']:.2f} mm）",
                    "误差大通常是 layout.json 里的坐标量错或填错，或标志被碰动了。逐个核对")
        except ValueError as e:
            rep.add("FAIL", f"无法做尺度校准：{e}", "补拍能看到更多标志的照片")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--layout", default=None, help="标志点坐标文件 layout.json")
    ap.add_argument("--sfm", action="store_true", help="再跑一次 COLMAP 检查（慢一些）")
    ap.add_argument("--all", action="store_true", help="folder 是试验根目录，检查其中每个时相子文件夹")
    a = ap.parse_args()
    layout = None
    if a.layout:
        with open(a.layout, encoding="utf-8") as f:
            layout = json.load(f)["markers"]
    folders = sorted(d for d in glob.glob(os.path.join(a.folder, "*")) if os.path.isdir(d)) if a.all else [a.folder]
    verdicts = []
    for d in folders:
        rep = check_folder(d, layout, a.sfm)
        rep.print(os.path.basename(os.path.normpath(d)))
        verdicts.append((os.path.basename(os.path.normpath(d)), rep.verdict()))
    if len(verdicts) > 1:
        print("\n===== 汇总 =====")
        for d, v in verdicts:
            print(f"{d}: {v}")
    sys.exit(1 if any(v == "不合格" for _, v in verdicts) else 0)


if __name__ == "__main__":
    main()

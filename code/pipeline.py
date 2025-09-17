import os, re, glob, sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# ---------- Helpers ----------
_num = re.compile(r'(\d+)')
def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in _num.split(Path(s).name)]

def mse(imageA, imageB):
    diff = imageA.astype("float32") - imageB.astype("float32")
    return float(np.mean(diff * diff))

def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

# ---------- 1) Extract frames ----------
def extract_multiple_videos(input_filenames, output_root, prefix="video",
                            start_index=1, skip_frames=4, max_frames_per_video=500, ext=".jpg"):
    """Extract frames from one or more videos into numbered JPGs."""
    if isinstance(input_filenames, (str, Path)):
        input_list = [str(input_filenames)]
    else:
        input_list = [str(p) for p in input_filenames]

    output_root = Path(output_root); ensure_dir(output_root)
    saved_counts = {}

    for vid_idx, vid_path in enumerate(input_list, start=1):
        if not Path(vid_path).exists():
            print(f"[WARN] File not found: {vid_path}"); saved_counts[vid_path] = 0; continue

        cap = cv2.VideoCapture(vid_path)
        if not cap.isOpened():
            print(f"[ERROR] Could not open video: {vid_path}"); saved_counts[vid_path] = 0; continue

        out_dir = output_root / f"{prefix}_{vid_idx}"
        ensure_dir(out_dir)

        frame_counter = start_index; saved = 0; read_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # save every (skip_frames+1)th frame
            if (read_idx % (skip_frames + 1)) == 0:
                if max_frames_per_video is not None and saved >= max_frames_per_video:
                    break
                fname = f"{frame_counter:06d}{ext}"
                cv2.imwrite(str(out_dir / fname), frame)
                saved += 1; frame_counter += 1
            read_idx += 1

        cap.release()
        print(f"[INFO] Saved {saved} frames from {vid_path} -> {out_dir}")
        saved_counts[vid_path] = saved

    return saved_counts

# ---------- 2) Load paired frames ----------
def load_pairs(real_dir, fake_dir, ext="*.jpg", to_size=(256,256), to_gray=True, limit=300):
    """Load the first N matching frames from two folders, aligned by natural order."""
    real_imgs = sorted(glob.glob(str(Path(real_dir)/ext)), key=_natural_key)
    fake_imgs = sorted(glob.glob(str(Path(fake_dir)/ext)), key=_natural_key)
    n = min(len(real_imgs), len(fake_imgs), limit if limit else 10**9)
    pairs = []

    for i in range(n):
        A = cv2.imread(real_imgs[i])
        B = cv2.imread(fake_imgs[i])
        if A is None or B is None:
            continue
        if to_gray:
            A = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY)
            B = cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
        if to_size:
            w, h = to_size
            A = cv2.resize(A, (w, h), interpolation=cv2.INTER_AREA)
            B = cv2.resize(B, (w, h), interpolation=cv2.INTER_AREA)
        pairs.append((A, B, real_imgs[i], fake_imgs[i]))
    return pairs

# ---------- 3) Compare frames with MSE/SSIM ----------
def compare_images(imageA, imageB):
    m = mse(imageA, imageB)
    dr = max(1e-6, float(imageA.max() - imageA.min()))  # avoid zero range
    s = ssim(imageA, imageB, data_range=dr)
    return m, float(s)

def evaluate_folders(real_frames_dir, fake_frames_dir, limit=300, preview_k=3, show_plots=True):
    pairs = load_pairs(real_frames_dir, fake_frames_dir, to_size=(256,256), to_gray=True, limit=limit)
    if not pairs:
        raise ValueError("No frame pairs found. Check paths and that frames were extracted.")

    mses, ssims, samples = [], [], []
    for A, B, ra, fb in pairs:
        m, s = compare_images(A, B)
        mses.append(m); ssims.append(s); samples.append((m, s, ra, fb))

    mses = np.array(mses); ssims = np.array(ssims)
    print(f"Compared {len(pairs)} frame pairs.")
    print(f"MSE  mean={mses.mean():.2f}  median={np.median(mses):.2f}")
    print(f"SSIM mean={ssims.mean():.4f} median={np.median(ssims):.4f}")

    # Show the 'most different' frames (lowest SSIM)
    worst_idx = np.argsort(ssims)[:preview_k]
    for i in worst_idx:
        m, s, ra, fb = samples[i]
        print(f"[LOW SSIM] {Path(ra).name} vs {Path(fb).name}  SSIM={s:.4f}, MSE={m:.2f}")
        if show_plots:
            A = cv2.imread(ra, cv2.IMREAD_GRAYSCALE)
            B = cv2.imread(fb, cv2.IMREAD_GRAYSCALE)
            A = cv2.resize(A, (256,256)); B = cv2.resize(B, (256,256))
            fig = plt.figure(figsize=(8,4))
            fig.suptitle(f"{Path(ra).name} vs {Path(fb).name}\nMSE: {m:.2f}, SSIM: {s:.4f}")
            ax = fig.add_subplot(1,2,1); ax.imshow(A, cmap="gray"); ax.set_title("Real"); ax.axis("off")
            ax = fig.add_subplot(1,2,2); ax.imshow(B, cmap="gray"); ax.set_title("Fake"); ax.axis("off")
            plt.show()

    # A simple heuristic decision you can talk through in the demo:
    avg_ssim = float(ssims.mean())
    likely_different = avg_ssim < 0.85   # tune this after seeing your videos
    return {
        "num_pairs": int(len(pairs)),
        "mse_mean": float(mses.mean()),
        "mse_median": float(np.median(mses)),
        "ssim_mean": avg_ssim,
        "ssim_median": float(np.median(ssims)),
        "likely_different": bool(likely_different)
    }

# ---------- 4) Optional: face-only comparison (needs mtcnn) ----------
def evaluate_face_only(real_frames_dir, fake_frames_dir, limit=200, preview_k=3, show_plots=True):
    from mtcnn.mtcnn import MTCNN
    det = MTCNN()
    real_imgs = sorted(glob.glob(str(Path(real_frames_dir)/"*.jpg")), key=_natural_key)
    fake_imgs = sorted(glob.glob(str(Path(fake_frames_dir)/"*.jpg")), key=_natural_key)
    n = min(len(real_imgs), len(fake_imgs), limit if limit else 10**9)

    def face_crop(img_bgr, min_conf=0.90, margin=0.2, size=224):
        faces = det.detect_faces(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if not faces:
            return None
        best = max(faces, key=lambda d: d.get("confidence", 0.0))
        if best.get("confidence", 0.0) < min_conf:
            return None
        x,y,w,h = best["box"]; x=max(0,x); y=max(0,y)
        H,W = img_bgr.shape[:2]
        pad = int(max(w,h)*margin)
        x0,y0 = max(0,x-pad), max(0,y-pad)
        x1,y1 = min(W,x+w+pad), min(H,y+h+pad)
        crop = img_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)

    mses, ssims, samples = [], [], []
    for i in range(n):
        A_bgr = cv2.imread(real_imgs[i]); B_bgr = cv2.imread(fake_imgs[i])
        if A_bgr is None or B_bgr is None:
            continue
        A = face_crop(A_bgr); B = face_crop(B_bgr)
        if A is None or B is None:
            continue
        m, s = compare_images(A, B)
        mses.append(m); ssims.append(s); samples.append((m, s, real_imgs[i], fake_imgs[i]))

    if not ssims:
        raise ValueError("No face pairs compared. Try better lighting/frontal faces or lower min_conf.")

    mses = np.array(mses); ssims = np.array(ssims)
    print(f"[FACE] Compared {len(ssims)} face pairs.")
    print(f"[FACE] MSE mean={mses.mean():.2f}  SSIM mean={ssims.mean():.4f}")

    worst_idx = np.argsort(ssims)[:preview_k]
    for i in worst_idx:
        m, s, ra, fb = samples[i]
        print(f"[FACE LOW SSIM] {Path(ra).name} vs {Path(fb).name}  SSIM={s:.4f}, MSE={m:.2f}")
        if show_plots:
            A = cv2.imread(ra); B = cv2.imread(fb)
            fig = plt.figure(figsize=(8,4))
            fig.suptitle(f"{Path(ra).name} vs {Path(fb).name}\nFace SSIM: {s:.4f}")
            ax = fig.add_subplot(1,2,1); ax.imshow(cv2.cvtColor(A, cv2.COLOR_BGR2RGB)); ax.set_title("Real"); ax.axis("off")
            ax = fig.add_subplot(1,2,2); ax.imshow(cv2.cvtColor(B, cv2.COLOR_BGR2RGB)); ax.set_title("Fake"); ax.axis("off")
            plt.show()

    return {
        "num_face_pairs": int(len(ssims)),
        "face_mse_mean": float(mses.mean()),
        "face_ssim_mean": float(ssims.mean())
    }

# ---------- 5) Main runner ----------
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    frames_dir = root / "out" / "frames"

    real_video = str(data_dir / "real_video.mp4")
    fake_video = str(data_dir / "fake_video.mp4")

    # 1) Extract frames from both videos (demo_1 = real, demo_2 = fake)
    extract_multiple_videos([real_video, fake_video], output_root=frames_dir,
                            prefix="demo", skip_frames=4, max_frames_per_video=500)

    real_frames = frames_dir / "demo_1"
    fake_frames = frames_dir / "demo_2"

    # 2) Full-frame comparison
    print("\n=== Full-frame comparison ===")
    summary = evaluate_folders(real_frames, fake_frames, limit=300, preview_k=3)
    print(summary)

    # 3) Optional: Face-only comparison
    try:
        print("\n=== Face-only comparison ===")
        face_summary = evaluate_face_only(real_frames, fake_frames, limit=300, preview_k=3)
        print(face_summary)
    except Exception as e:
        print(f"[FACE] Skipped face-only comparison: {e}")
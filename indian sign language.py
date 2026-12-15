import sys
import re
import hashlib
import collections
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# config
ROOT = Path(__file__).resolve().parent
CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MODEL_PATH = ROOT / "sign_model.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 224
EPOCHS = 3
BATCH = 32
LR = 1e-3
TRAIN_FRAC = 0.8
GAP = 15          # frames skipped between train and val so near-duplicates don't leak
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

IMG_EXT = {".jpg", ".jpeg"}


# data helpers
def time_key(path):
    """Numbers in the filename (Image_1679027619_2595825 -> [1679027619, 2595825])."""
    return [int(n) for n in re.findall(r"\d+", Path(path).stem)]


def class_files(letter):
    d = ROOT / letter
    if not d.is_dir():
        return []
    files = [f for f in d.iterdir() if f.suffix.lower() in IMG_EXT]
    return sorted(files, key=time_key)


def split_by_time():
    """First 80% of each letter (by timestamp) -> train, last 20% -> val, with a gap."""
    train, val = [], []
    for letter in CLASSES:
        files = class_files(letter)
        cut = int(TRAIN_FRAC * len(files))
        y = CLASS_TO_IDX[letter]
        train += [(f, y) for f in files[:max(cut - GAP, 0)]]
        val += [(f, y) for f in files[cut:]]
    return train, val


class SignDataset(Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), y


TF_TRAIN = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])  # no horizontal flip: it can change the meaning of a sign
TF_VAL = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(pretrained):
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    return model


# 1. clean
def clean():
    counts, formats, seen = {}, collections.Counter(), {}
    bad, dupes = [], []
    for letter in CLASSES:
        n = 0
        for f in class_files(letter):
            try:
                with Image.open(f) as im:
                    im.verify()
                with Image.open(f) as im:
                    formats[(im.size, im.mode)] += 1
            except Exception:
                bad.append(f)
                continue
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if h in seen:
                dupes.append((f, seen[h]))
            else:
                seen[h] = f
            n += 1
        counts[letter] = n
        print(letter, n, flush=True)

    print("images per class:", counts)
    print("total images    :", sum(counts.values()))
    print("size/mode combos:", dict(formats))
    print("corrupt files   :", len(bad))
    for f in bad:
        print("   ", f)
    print("exact duplicates:", len(dupes))
    for a, b in dupes[:20]:
        print("   ", a.name, "==", b.name)
    if counts:
        lo, hi = min(counts.values()), max(counts.values())
        if lo and hi / lo > 2:
            print("WARNING: class imbalance (largest class > 2x smallest)")


# 2. train
def train():
    import matplotlib.pyplot as plt

    torch.manual_seed(0)
    tr_s, va_s = split_by_time()
    print(f"train {len(tr_s)} | val {len(va_s)} | device {DEV}")
    tr = DataLoader(SignDataset(tr_s, TF_TRAIN), batch_size=BATCH, shuffle=True, num_workers=0)
    va = DataLoader(SignDataset(va_s, TF_VAL), batch_size=BATCH, num_workers=0)

    model = build_model(pretrained=True).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    loss_fn = nn.CrossEntropyLoss()

    hist = {"tr_loss": [], "va_loss": [], "tr_acc": [], "va_acc": []}
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in tr:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == y).sum().item()
            tn += len(y)
        sched.step()

        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(DEV), y.to(DEV)
                out = model(x)
                vl += loss_fn(out, y).item() * len(y)
                vc += (out.argmax(1) == y).sum().item()
                vn += len(y)

        hist["tr_loss"].append(tl / tn)
        hist["va_loss"].append(vl / max(vn, 1))
        hist["tr_acc"].append(tc / tn)
        hist["va_acc"].append(vc / max(vn, 1))
        print(f"epoch {ep + 1:2d} | train loss {hist['tr_loss'][-1]:.4f} acc {hist['tr_acc'][-1]:.4f}"
              f" | val loss {hist['va_loss'][-1]:.4f} acc {hist['va_acc'][-1]:.4f}")

        if hist["va_acc"][-1] > best:
            best = hist["va_acc"][-1]
            torch.save({"model": model.state_dict(), "classes": CLASSES}, MODEL_PATH)

    print(f"best val acc {best:.4f} -> saved {MODEL_PATH.name}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["tr_loss"], label="train")
    ax[0].plot(hist["va_loss"], label="val")
    ax[0].set_title("Loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(hist["tr_acc"], label="train")
    ax[1].plot(hist["va_acc"], label="val")
    ax[1].set_title("Accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "training_curves.png", dpi=150)
    print("saved training_curves.png")


# 3. evaluate
def evaluate():
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    ck = torch.load(MODEL_PATH, map_location=DEV)
    model = build_model(pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(DEV).eval()

    _, va_s = split_by_time()
    va = DataLoader(SignDataset(va_s, TF_VAL), batch_size=BATCH, num_workers=0)

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in va:
            y_pred += model(x.to(DEV)).argmax(1).cpu().tolist()
            y_true += y.tolist()

    print("accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print(classification_report(y_true, y_pred, labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (validation)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(ROOT / "confusion_matrix.png", dpi=150)
    print("saved confusion_matrix.png")

    pairs = [(cm[i, j], CLASSES[i], CLASSES[j])
             for i in range(len(CLASSES)) for j in range(len(CLASSES))
             if i != j and cm[i, j] > 0]
    print("top confused pairs (count, true -> predicted):")
    for n, t, p in sorted(pairs, reverse=True)[:10]:
        print(f"   {n:3d}  {t} -> {p}")


# 4. webcam
def webcam():
    import cv2, urllib.request
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    ck = torch.load(MODEL_PATH, map_location=DEV)
    model = build_model(pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(DEV).eval()

    # hand detector: the new MediaPipe API needs a small model file (downloaded once)
    task_path = ROOT / "hand_landmarker.task"
    if not task_path.exists():
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, str(task_path))
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=task_path.read_bytes()),
        num_hands=2, running_mode=vision.RunningMode.IMAGE)
    detector = vision.HandLandmarker.create_from_options(opts)

    # skeleton drawn like the dataset (MediaPipe default colours, BGR)
    RED, GREEN, BLUE, YELLOW = (48, 48, 255), (48, 255, 48), (192, 101, 21), (0, 204, 255)
    GRAY, PURPLE, PEACH, WHITE = (128, 128, 128), (128, 64, 128), (180, 229, 255), (224, 224, 224)
    CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
            (9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
    PALM = {(0,1),(0,5),(5,9),(9,13),(13,17),(0,17)}

    def point_color(i):
        if i in (0, 1, 5, 9, 13, 17): return RED
        if i in (2, 3, 4):    return PEACH
        if i in (6, 7, 8):    return PURPLE
        if i in (10, 11, 12): return YELLOW
        if i in (14, 15, 16): return GREEN
        return BLUE

    def draw_hand(canvas, pts):
        for a, b in CONN:
            cv2.line(canvas, pts[a], pts[b], GRAY if (a, b) in PALM else point_color(b), 3)
        for i, pt in enumerate(pts):
            cv2.circle(canvas, pt, 7, WHITE, -1)
            cv2.circle(canvas, pt, 5, point_color(i), -1)

    recent = collections.deque(maxlen=8)   # smoothing so the letter doesn't flicker
    flip = False                           # set True if predictions look mirrored
    cap = cv2.VideoCapture(0)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (640, 480))
        if flip:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        canvas = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

        label = ""
        if res.hand_landmarks:
            for lm in res.hand_landmarks:
                draw_hand(canvas, [(int(pt.x * w), int(pt.y * h)) for pt in lm])
            img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            x = TF_VAL(img).unsqueeze(0).to(DEV)
            with torch.no_grad():
                probs = torch.softmax(model(x), 1)[0]
            conf, idx = probs.max(0)
            if conf > 0.6:
                recent.append(CLASSES[idx.item()])
            if recent:
                label = collections.Counter(recent).most_common(1)[0][0]
        else:
            recent.clear()

        cv2.putText(canvas, label, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
        cv2.imshow("Model input + prediction (q to quit)", canvas)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# entry point
if __name__ == "__main__":
    modes = {"clean": clean, "train": train, "eval": evaluate, "webcam": webcam}
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        print(__doc__)
        sys.exit(1)
    modes[sys.argv[1]]()
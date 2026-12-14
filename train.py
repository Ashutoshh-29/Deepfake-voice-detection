"""Train the real-vs-fake voice CNN on ASVspoof 2019 (Logical Access).

Features of this training script
  * all genuine and spoofed training clips (--n-real / --n-fake) with class weights in the loss
  * AdamW + cosine learning-rate schedule + label smoothing (steady training)
  * augmentation: noise, gain, random silence, band-limiting, MP3/Opus compression, SpecAugment
  * your own recordings:  --extra-real FOLDER  --extra-fake FOLDER  (some are held out for testing)
  * the best epoch is chosen by the development-set EER, not by accuracy at 50 %
  * the final test uses the same 1,600 evaluation clips as evaluate.py

Expected folder layout (this is how the dataset downloads):

  LA/
    ASVspoof2019_LA_train/flac/*.flac
    ASVspoof2019_LA_dev/flac/*.flac
    ASVspoof2019_LA_eval/flac/*.flac
    ASVspoof2019_LA_cm_protocols/
        ASVspoof2019.LA.cm.train.trn.txt
        ASVspoof2019.LA.cm.dev.trl.txt
        ASVspoof2019.LA.cm.eval.trl.txt

Run on Google Colab (GPU runtime). Upload model_def.py, augment.py, train_utils.py
and this file, then for example:

  python train.py --root /content/LA --epochs 25
  python train.py --root /content/LA --epochs 25 \\
         --extra-real /content/my_real --extra-fake /content/my_fake

Output: model.pt, model_meta.json, train_results.json
Copy model.pt next to main.py to use it in the web app.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import augment as aug
from model_def import SpoofCNN, fix_length, load_audio, to_logmel
from train_utils import eer_and_threshold, metrics_at, pick_clips, split_windows

def read_protocol(path):
    """Each line: SPEAKER FILE_ID - ATTACK_ID LABEL  (label = bonafide/spoof)."""
    items = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            label = 0 if parts[-1] == "bonafide" else 1
            items.append((parts[1], label))
    return items


def sample_balanced(items, per_class, seed=42):
    """ASVspoof is heavily skewed toward spoof; take equal numbers of each.

    evaluate.py and train_rf.py import this function.
    """
    return pick_clips(items, per_class, per_class, seed)


AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a"}


def to_int16(y):
    return (np.clip(y, -1, 1) * 32767).astype(np.int16)


def to_float(w):
    return w.astype(np.float32) / 32767.0


def protocol(root, name):
    return read_protocol(os.path.join(root, "ASVspoof2019_LA_cm_protocols", name))


def load_asvspoof(root, split, items, tag):
    waves, labels = [], []
    for n, (fid, label) in enumerate(items, start=1):
        path = os.path.join(root, f"ASVspoof2019_LA_{split}", "flac", fid + ".flac")
        try:
            waves.append(to_int16(fix_length(load_audio(path))))
            labels.append(label)
        except Exception as e:
            print(f"  skipped {path}: {e}")
        if n % 1000 == 0:
            print(f"  [{tag}] {n}/{len(items)}")
    return np.stack(waves), np.array(labels)


def load_folder(folder):
    if not os.path.isdir(folder):
        raise SystemExit(f"Folder not found: {folder}\nCreate it and upload your audio files first "
                         f"(Colab: Files panel on the left, or !mkdir -p {folder}).")
    files = []
    for name in sorted(os.listdir(folder)):
        if os.path.splitext(name)[1].lower() in AUDIO_EXT:
            try:
                files.append((name, load_audio(os.path.join(folder, name))))
            except Exception as e:
                print(f"  skipped {name}: {e}")
    if not files:
        print(f"  WARNING: no usable audio files found in {folder}")
    return files


def build_extra(real_dir, fake_dir, holdout, repeat, seed):
    """Your own recordings: most go to training (repeated, with augmentation), some are held out."""
    rng = random.Random(seed)
    train_w, train_l, hold = [], [], []
    for folder, label in ((real_dir, 0), (fake_dir, 1)):
        if not folder:
            continue
        files = load_folder(folder)
        rng.shuffle(files)
        k = int(round(len(files) * holdout)) if len(files) >= 3 else 0
        if holdout > 0 and len(files) >= 3:
            k = max(k, 1)
        print(f"  {folder}: {len(files)} files -> {len(files) - k} for training, {k} held out for testing")
        hold += [(name, label, y) for name, y in files[:k]]
        for name, y in files[k:]:
            for window in split_windows(y):
                w = to_int16(fix_length(window))
                for _ in range(repeat):
                    train_w.append(w)
                    train_l.append(label)
    return train_w, train_l, hold


def apply_codec(waves, fraction):
    n = int(len(waves) * fraction)
    if n == 0:
        return
    print(f"Compressing {n} training clips with random MP3/Opus bitrates (needs ffmpeg)...")
    for k, i in enumerate(np.random.choice(len(waves), n, replace=False), start=1):
        try:
            waves[i] = to_int16(aug.codec_roundtrip(to_float(waves[i])))
        except FileNotFoundError:
            print("  ffmpeg not found - skipping compression augmentation.")
            return
        except Exception as e:
            print(f"  one clip could not be compressed: {e}")
        if k % 500 == 0:
            print(f"  compressed {k}/{n}")


class WaveDataset(Dataset):
    def __init__(self, waves, labels, train, augment=True, specaug=True):
        self.waves, self.labels, self.augment, self.specaug = waves, labels, augment, specaug
        # evaluation sets never change, so their spectrograms are computed once
        self.specs = None if train else [to_logmel(to_float(w)) for w in waves]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.specs is not None:
            spec = self.specs[i]
        else:
            y = to_float(self.waves[i])
            if self.augment:
                y = aug.random_waveform_augment(y)
            spec = to_logmel(y)
            if self.specaug and np.random.rand() < 0.8:
                spec = aug.spec_augment(spec)
        return torch.from_numpy(spec).unsqueeze(0), int(self.labels[i])


@torch.no_grad()
def get_scores(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


@torch.no_grad()
def file_p_fake(model, y, device):
    """Average P(fake) over the 4 s windows of a whole file (the same rule the web app uses)."""
    model.eval()
    x = torch.tensor(np.stack([to_logmel(fix_length(c)) for c in split_windows(y)])).unsqueeze(1).to(device)
    return float(torch.softmax(model(x), dim=1)[:, 1].mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the ASVspoof2019 LA folder")
    ap.add_argument("--n-real", type=int, default=2580, help="genuine training clips (2580 = all)")
    ap.add_argument("--n-fake", type=int, default=5000, help="spoofed training clips")
    ap.add_argument("--dev-per-class", type=int, default=833)
    ap.add_argument("--eval-per-class", type=int, default=800, help="800 = same clips as evaluate.py")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--specaug", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--codec-fraction", type=float, default=0.25, help="share of training clips compressed with MP3/Opus")
    ap.add_argument("--extra-real", help="folder with your own REAL recordings")
    ap.add_argument("--extra-fake", help="folder with AI-generated (FAKE) clips")
    ap.add_argument("--extra-holdout", type=float, default=0.3, help="share of your own files kept out for testing")
    ap.add_argument("--extra-repeat", type=int, default=6, help="how many times each of your training windows is repeated")
    ap.add_argument("--init", help="start from existing weights, e.g. model.pt")
    ap.add_argument("--cache", help="file to store the loaded training audio, e.g. /content/train_cache.npz")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--out", default="model.pt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # ---- training audio (ASVspoof) ----
    cfg = np.array([args.n_real, args.n_fake])
    waves = labels = None
    if args.cache and os.path.exists(args.cache):
        z = np.load(args.cache)
        if np.array_equal(z["cfg"], cfg):
            waves, labels = z["waves"], z["labels"]
            print("Loaded training audio from cache:", args.cache)
    if waves is None:
        print("Loading training audio (slow, one time)...")
        items = pick_clips(protocol(args.root, "ASVspoof2019.LA.cm.train.trn.txt"), args.n_real, args.n_fake, args.seed)
        waves, labels = load_asvspoof(args.root, "train", items, "train")
        if args.cache:
            np.savez(args.cache, waves=waves, labels=labels, cfg=cfg)

    # ---- your own recordings ----
    hold = []
    if args.extra_real or args.extra_fake:
        print("Loading your own recordings...")
        xw, xl, hold = build_extra(args.extra_real, args.extra_fake, args.extra_holdout, args.extra_repeat, args.seed)
        if xw:
            waves = np.concatenate([waves, np.stack(xw)])
            labels = np.concatenate([labels, np.array(xl)])

    if args.augment:
        apply_codec(waves, args.codec_fraction)
    print(f"Training clips: {len(labels)} (real {int((labels == 0).sum())}, fake {int((labels == 1).sum())})")

    # ---- development and evaluation sets ----
    print("Loading development and evaluation audio...")
    dev_items = pick_clips(protocol(args.root, "ASVspoof2019.LA.cm.dev.trl.txt"), args.dev_per_class, args.dev_per_class)
    eval_items = pick_clips(protocol(args.root, "ASVspoof2019.LA.cm.eval.trl.txt"), args.eval_per_class, args.eval_per_class)
    dw, dl = load_asvspoof(args.root, "dev", dev_items, "dev")
    ew, el = load_asvspoof(args.root, "eval", eval_items, "eval")

    train_ds = WaveDataset(waves, labels, True, args.augment, args.specaug)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              persistent_workers=args.num_workers > 0)
    dev_loader = DataLoader(WaveDataset(dw, dl, False), batch_size=64)
    eval_loader = DataLoader(WaveDataset(ew, el, False), batch_size=64)

    # ---- model, loss, optimiser ----
    model = SpoofCNN().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
        print("Starting from weights:", args.init)
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_eer, best_thr = 1.0, 0.5
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, lr_now = 0.0, optimizer.param_groups[0]["lr"]
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
        scheduler.step()

        y_dev, p_dev = get_scores(model, dev_loader, device)
        eer, thr = eer_and_threshold(y_dev, p_dev)
        m = metrics_at(y_dev, p_dev, 0.5)
        print(f"Epoch {epoch:02d} | loss {running / len(train_ds):.4f} | dev acc {m['accuracy']:.3f} "
              f"| dev EER {eer:.3f} | lr {lr_now:.6f}")
        if eer < best_eer:
            best_eer, best_thr = eer, thr
            torch.save(model.state_dict(), args.out)
            print(f"  saved best model (dev EER {eer:.3f}) -> {args.out}")

    # ---- final test with the best checkpoint ----
    model.load_state_dict(torch.load(args.out, map_location=device))
    y_ev, p_ev = get_scores(model, eval_loader, device)
    eer_ev, _ = eer_and_threshold(y_ev, p_ev)
    at_half, at_dev = metrics_at(y_ev, p_ev, 0.5), metrics_at(y_ev, p_ev, best_thr)
    print(f"\nFINAL eval ({len(y_ev)} clips): accuracy {at_half['accuracy']:.4f} | EER {eer_ev:.4f} | "
          f"precision {at_half['precision']:.4f} | recall {at_half['recall']:.4f} | F1 {at_half['f1']:.4f}")
    print("confusion matrix [[real->real, real->fake], [fake->real, fake->fake]]:", at_half["confusion_matrix"])
    print(f"With the dev-EER threshold {best_thr:.3f}: accuracy {at_dev['accuracy']:.4f}, recall {at_dev['recall']:.4f}, "
          f"false alarms {at_dev['confusion_matrix'][0][1]}")

    results = {"dev_eer": best_eer, "dev_threshold": best_thr, "eval_eer": eer_ev, "eval_at_0.5": at_half,
               "eval_at_dev_threshold": at_dev, "settings": vars(args)}
    if hold:
        ok = 0
        print("\nYour own held-out recordings (never used for training):")
        for name, label, y in hold:
            p = file_p_fake(model, y, device)
            pred = 1 if p > 0.5 else 0
            ok += int(pred == label)
            print(f"  {name:35} true: {'fake' if label else 'real'} | model: {'fake' if pred else 'real'} "
                  f"({max(p, 1 - p) * 100:.0f}%) {'OK' if pred == label else 'WRONG'}")
        results["own_holdout"] = {"files": len(hold), "correct": ok}
        print(f"  correct: {ok} of {len(hold)}")
    json.dump(results, open("train_results.json", "w"), indent=2)
    json.dump({"threshold": best_thr, "dev_eer": best_eer}, open("model_meta.json", "w"), indent=2)
    print("\nSaved train_results.json and model_meta.json")


if __name__ == "__main__":
    main()

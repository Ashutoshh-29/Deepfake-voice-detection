"""Train the second algorithm (Random Forest on MFCC statistics) and save it for the web app.

Run it in the same place as train.py (Google Colab), after uploading model_def.py,
train.py, evaluate.py and this file:

  pip install scikit-learn==1.9.1        # use the SAME version as on your laptop (see pip freeze)
  python train_rf.py --root /content/LA --per-class 1000

Output: rf_model.joblib  ->  download it and put it next to main.py.
If the file is missing, the web app simply shows the CNN result only.
"""
import argparse

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier

from evaluate import extract, get_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the ASVspoof2019 LA folder")
    ap.add_argument("--per-class", type=int, default=1000, help="clips per class (real and fake)")
    ap.add_argument("--out", default="rf_model.joblib")
    args = ap.parse_args()

    print("scikit-learn version:", sklearn.__version__)
    items = get_items(args.root, "ASVspoof2019.LA.cm.train.trn.txt", args.per_class)
    X, _, y = extract(args.root, "train", items, want_logmel=False)

    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    rf.fit(X, y)
    print("accuracy on the training clips:", round(rf.score(X, y), 4))
    joblib.dump(rf, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
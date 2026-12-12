"""Optional closed-set experiment. Only aggregate scores are written to disk."""
import argparse
import hashlib
from contextlib import chdir
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC

from digits import save_csv
from third_party.align_dlib import AlignDlib


def encode(content, aligner, net, training):
    bgr = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Unreadable input')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    boxes = aligner.getAllFaceBoundingBoxes(rgb)
    if len(boxes) != 1:
        raise ValueError('Expected one detected face per image')
    crop = aligner.align(96, rgb, bb=boxes[0], landmarkIndices=aligner.OUTER_EYES_AND_NOSE)
    if training:
        # Match the original training JPEG round trip, without writing any images.
        ok, buf = cv2.imencode('.jpg', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError('JPEG encoding failed')
        crop = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    net.setInput(cv2.dnn.blobFromImage(crop, scalefactor=1/255, size=(96, 96)))
    out = net.forward().reshape(-1).copy()
    if out.shape != (128,) or not np.isclose(np.linalg.norm(out), 1, atol=.01):
        raise ValueError('Invalid embedding')
    return out


def run(train, test, models):
    cv2.setNumThreads(1)
    # Some Windows builds require ASCII filenames when loading weights.
    with chdir(models):
        aligner = AlignDlib('shape_predictor_68_face_landmarks.dat')
        net = cv2.dnn.readNetFromTorch('nn4.small2.v1.t7')
    seen = set()

    def read(folder, training):
        features, targets = [], []
        for path in sorted(folder.glob('*/*.jpg')):
            content = path.read_bytes()
            key = hashlib.sha256(content).digest()
            if key in seen:
                raise ValueError('Duplicate image across inputs')
            seen.add(key)
            features.append(encode(content, aligner, net, training))
            targets.append(path.parent.name)
        if not targets:
            raise ValueError('Expected identity/*.jpg directories')
        return np.stack(features), np.array(targets)

    x, y = read(train, True)
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) < 2 or min(counts) < 5:
        raise ValueError('Five-fold CV requires at least 5 images for each of at least 2 classes')
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    comparison = []
    for c in (.1, 1, 10):
        model = SVC(C=c, kernel='linear', probability=True, random_state=42)
        scores = cross_val_score(model, x, y, cv=folds, scoring='accuracy')
        model.fit(x, y)
        comparison.append(dict(C=c, cv_accuracy=float(scores.mean()),
                               support_vectors=int(model.n_support_.sum())))
        if c == 1:
            fixed = model
    heldout, truth = read(test, False)
    if set(truth) != set(labels):
        raise ValueError('Training and test identities must match')
    guess = fixed.classes_[fixed.predict_proba(heldout).argmax(axis=1)]
    report = dict(classes=len(labels), train=len(y), test=len(truth), C=1,
                  correct=int(np.sum(guess == truth)), accuracy=float(np.mean(guess == truth)))
    save_csv('face_cv.csv', comparison)
    save_csv('face_test.csv', [report])
    print(comparison, report)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ['train', 'test', 'models']:
        cli.add_argument('--' + name, required=True, type=Path)
    args = cli.parse_args()
    run(args.train, args.test, args.models)

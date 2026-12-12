"""Reproduce the Digits comparisons and audit systematic mistakes in the training folds."""
import csv
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import scale
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 42
CONFIGS = [(1, .001), (.1, .001), (1, .01)]


def save_csv(name, rows):
    folder = ROOT / 'results'
    folder.mkdir(exist_ok=True)
    with (folder / name).open('w', encoding='utf8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit(y, pred):
    """Separate false positives for 8 from correct predictions of 8."""
    cm = confusion_matrix(y, pred, labels=np.arange(10))
    correct = int(cm.trace())
    wrong = int(cm.sum()) - correct
    to_eight = int(cm[:, 8].sum() - cm[8, 8])
    return dict(n=len(y), correct=correct, errors=wrong, false_eights=to_eight,
                seven_as_eight=int(cm[7, 8]), accuracy=round(correct / len(y), 6),
                macro_f1=round(f1_score(y, pred, average='macro'), 6))


def classify(x, y):
    # 保留原实验的顺序划分。交叉验证只在前 898 张中进行。
    cut = len(y) // 2
    train, test = x[:cut], x[cut:]
    labels, truth = y[:cut], y[cut:]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, labels))
    scores, matrices = [], []
    for c, gamma in CONFIGS:
        model = SVC(kernel='rbf', C=c, gamma=gamma)
        oof = cross_val_predict(model, train, labels, cv=folds)
        model.fit(train, labels)
        predicted = model.predict(test)
        for split, actual, guess in [('train_oof', labels, oof), ('test', truth, predicted)]:
            scores.append(dict(split=split, C=c, gamma=gamma, **audit(actual, guess)))
            cm = confusion_matrix(actual, guess, labels=np.arange(10))
            for digit, counts in enumerate(cm):
                matrices.append(dict(split=split, C=c, gamma=gamma, actual=digit,
                                     **{f'pred_{i}': n for i, n in enumerate(counts)}))
    return scores, matrices


def cluster(x, y):
    # 真实标签只在聚类完成后用来计算 ARI。
    z = scale(x)
    components = PCA(n_components=10, svd_solver='full').fit(z).components_
    rows = []
    for init, k, repeats in [('k-means++', 10, 10), ('random', 10, 10),
                             ('PCA', 10, 1), ('k-means++', 8, 10)]:
        m = KMeans(n_clusters=k, n_init=repeats, random_state=SEED,
                   init=components if init == 'PCA' else init).fit(z)
        sil = silhouette_score(z, m.labels_, sample_size=300, random_state=SEED)
        rows.append(dict(init=init, k=k, n_init=repeats, inertia=round(m.inertia_, 2),
                         ARI=round(adjusted_rand_score(y, m.labels_), 6),
                         silhouette=round(sil, 6)))
    return rows


def main():
    x, y = load_digits(return_X_y=True)
    with threadpool_limits(limits=1):
        scores, matrices = classify(x, y)
        groups = cluster(x, y)
    save_csv('svm.csv', scores)
    save_csv('confusion.csv', matrices)
    save_csv('kmeans.csv', groups)
    for row in scores + groups:
        print(row)


if __name__ == '__main__':
    main()

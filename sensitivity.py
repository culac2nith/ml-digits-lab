"""Does a large RBF gamma always send most errors to class 8?"""
from collections import Counter

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from digits import audit, save_csv


def compare(x, y, splits=20):
    # 同一轮中两个 gamma 共用一份划分，只让 gamma 改变。
    rows = []
    for seed in range(splits):
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=len(y) // 2, random_state=seed)
        train, test = next(splitter.split(x, y))
        for gamma in (.001, .01):
            model = SVC(C=1, gamma=gamma).fit(x[train], y[train])
            pred = model.predict(x[test])
            mistakes = pred[pred != y[test]]
            counts = np.bincount(mistakes, minlength=10)
            rows.append(dict(seed=seed, gamma=gamma, **audit(y[test], pred),
                             most_frequent_wrong_prediction=int(counts.argmax()) if len(mistakes) else -1,
                             most_frequent_count=int(counts.max())))
    return rows


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        rows = compare(*load_digits(return_X_y=True))
    save_csv('sensitivity.csv', rows)
    for gamma in (.001, .01):
        group = [r for r in rows if r['gamma'] == gamma]
        acc = [r['accuracy'] for r in group]
        shares = [r['false_eights'] / r['errors'] for r in group if r['errors']]
        print(gamma, 'accuracy mean/min/max', np.mean(acc), min(acc), max(acc))
        print('false 8 share median/min/max', np.median(shares), min(shares), max(shares))
        print('most common wrong class', Counter(r['most_frequent_wrong_prediction'] for r in group))
    print('baseline wins', sum(a['correct'] > b['correct'] for a,b in zip(rows[::2], rows[1::2])))

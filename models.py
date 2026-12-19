"""Rebuild the model summaries from a local input. No names or raw rows are written."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FIELDS = [
    'AI Adoption Rate (%)', 'AI-Generated Content Volume (TBs per year)',
    'Job Loss Due to AI (%)', 'Revenue Increase Due to AI (%)',
    'Human-AI Collaboration Rate (%)', 'Consumer Trust in AI (%)',
    'Market Share of AI Companies (%)',
]
TARGET = 'Regulation Status'
LABELS = ['Lenient', 'Moderate', 'Strict']


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    x = np.array([[float(r[k]) if r[k].strip() else np.nan for k in FIELDS] for r in rows])
    y = np.array([LABELS.index(r[TARGET]) for r in rows])
    if len(rows) < 10 or np.isinf(x).any() or np.isnan(x).all(axis=0).any():
        raise ValueError('Need at least 10 rows and usable values in every column')
    return x, y


def group(x):
    imputed = np.where(np.isnan(x), np.nanmedian(x, axis=0), x)
    if (np.ptp(imputed, axis=0) == 0).any():
        raise ValueError('Each indicator must vary')
    z = StandardScaler().fit_transform(imputed)
    model = KMeans(n_clusters=4, n_init='auto', random_state=42).fit(z)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(z)
    centers = pca.transform(model.cluster_centers_)
    nearest = np.linalg.norm(coords[:, None] - centers, axis=2).argmin(axis=1)
    # Coarse, independently sorted positions for the three-feature view.
    raw = imputed[:, [0, 1, 3]]
    bins = np.minimum(9, np.floor(10 * (raw - raw.min(0)) / np.ptp(raw, axis=0))).astype(int)
    groups = []
    for i in range(4):
        keep = model.labels_ == i
        if not keep.any():
            raise ValueError('Need at least four distinct rows')
        groups.append(dict(
            size=int(keep.sum()), profile=model.cluster_centers_[i].round(3).tolist(),
            center=centers[i].round(3).tolist(), shifted=int((nearest[keep] != i).sum()),
            points=sorted([*xy, int(n)] for xy, n in zip(coords[keep].round(2).tolist(),
                                                         nearest[keep])),
            bins=sorted(bins[keep].tolist())))
    return dict(groups=groups, filled=int(np.isnan(x).sum()),
                variance=pca.explained_variance_ratio_.round(6).tolist())


def trace(forest, values):
    tree = forest.estimators_[0]
    point = np.array([values], dtype=np.float32)
    # Use the fitted path for branch directions. Rounding is for display only.
    nodes = set(tree.decision_path(point).indices)
    branch, node = [], 0
    while tree.tree_.children_left[node] >= 0:
        left = tree.tree_.children_left[node]
        take_left = left in nodes
        branch.append([int(tree.tree_.feature[node]), round(float(tree.tree_.threshold[node]), 3),
                       bool(take_left)])
        node = left if take_left else tree.tree_.children_right[node]
    assert node == tree.apply(point)[0]
    return dict(example=values, branch=branch, first=int(tree.predict(point)[0]),
                forest=int(forest.predict(point)[0]))


def classify(x, y):
    # A separate example. No values from the cluster fit enter this split.
    train_x, _, train_y, _ = train_test_split(x[:, [0, 4]], y, test_size=.2, random_state=42)
    if np.isnan(train_x).any() or len(set(train_y)) != len(LABELS):
        raise ValueError('Forest training needs complete predictors and three classes')
    forest = RandomForestClassifier(n_estimators=10, random_state=0).fit(train_x, train_y)
    return [trace(forest, v) for v in [[20, 75], [50, 50], [80, 25], [70, 80]]]


def analyse(path):
    x, y = load(path)
    return dict(**group(x), routes=classify(x, y))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyse(args.input)
    with args.out.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')

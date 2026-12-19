"""Create chart inputs without exporting vehicle rows, signal values or site coordinates."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import correlation

VARS = ['cyl', 'disp', 'hp', 'drat', 'wt', 'qsec']
CLASSES = ['2seater', 'compact', 'midsize', 'minivan', 'pickup', 'subcompact', 'suv']
HEADER = ['layer', 'positive', 'locations', 'nonpositive', 'missing']


def finite(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError('Expected a finite number')
    return v


def vehicles(mpg, cars):
    hist = defaultdict(Counter)
    for row in csv.DictReader(mpg):
        if row['class'] not in CLASSES:
            raise ValueError('Unexpected vehicle class')
        hist[row['class']][int(row['hwy'])] += 1
    if set(hist) != set(CLASSES):
        raise ValueError('Missing vehicle class')
    records = list(csv.DictReader(cars))
    cols = [[finite(row[name]) for row in records] for name in VARS]
    matrix = [[round(correlation(a, b), 5) for b in cols] for a in cols]
    return dict(highway={k: sorted(hist[k].items()) for k in CLASSES},
                names=VARS, correlations=matrix, samples=len(records))


def spectrum(stream):
    """Group positive readings by sorted frequency. Count a repeated site once per layer."""
    reader = csv.reader(stream)
    header = next(reader)
    if header[1:3] != ['latitude', 'longitude']:
        raise ValueError('Expected two location columns after the leading field')
    indices = sorted((i for i in range(3, len(header))
                      if header[i].strip() and not header[i].startswith('Unnamed')),
                     key=lambda i: finite(header[i]))
    if not indices or len(set(float(header[i]) for i in indices)) != len(indices):
        raise ValueError('Missing or duplicate frequency columns')
    hits = [0] * len(indices)
    missing = [0] * len(indices)
    # A bit per site records presence, even if a location was measured repeatedly.
    masks = [0] * len(indices)
    sites = {}
    n = 0
    for row in reader:
        if len(row) != len(header):
            raise ValueError('Inconsistent row length')
        lat, lon = map(finite, row[1:3])
        if abs(lat) > 90 or abs(lon) > 180:
            raise ValueError('Invalid location')
        bit = 1 << sites.setdefault((lat, lon), len(sites))
        n += 1
        for j, i in enumerate(indices):
            if not row[i].strip():
                missing[j] += 1
            elif finite(row[i]) > 0:
                hits[j] += 1
                masks[j] |= bit
    if not n:
        raise ValueError('No observations')
    visible = 0
    result = []
    for j, (pos, mask, absent) in enumerate(zip(hits, masks, missing), 1):
        visible |= mask
        result.append([j, pos, mask.bit_count(), n - pos - absent, absent])
    return result, dict(rows=n, sites=len(sites), visible=visible.bit_count())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mpg', type=Path)
    parser.add_argument('cars', type=Path)
    parser.add_argument('spectrum', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    def source(p):
        return p.open(encoding='utf-8-sig', newline='')
    with source(args.mpg) as mpg, source(args.cars) as cars:
        charts = vehicles(mpg, cars)
    with source(args.spectrum) as signal:
        layers, charts['coverage'] = spectrum(signal)
    args.out.mkdir(exist_ok=False)
    with (args.out/'charts.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(charts, f, separators=(',', ':'), allow_nan=False)
        f.write('\n')
    with (args.out/'layers.csv').open('x', encoding='utf8', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows([HEADER] + layers)

"""Validate the published summaries and build a standalone HTML viewer."""
import argparse
import csv
import json
from pathlib import Path

from summarise import CLASSES, HEADER, VARS

ROOT = Path(__file__).resolve().parent


def read_layers(path, coverage):
    layers = []
    with path.open(newline='', encoding='utf-8') as f:
        rows = csv.reader(f)
        if next(rows) != HEADER:
            raise ValueError('Unexpected layer header')
        for i, row in enumerate(rows, 1):
            layer, hits, locations, below, absent = map(int, row)
            if (layer != i or min(hits, locations, below, absent) < 0
                    or hits + below + absent != coverage['rows']
                    or locations > min(hits, coverage['visible'])
                    or bool(hits) != bool(locations)):
                raise ValueError(f'Inconsistent counts for layer {i}')
            layers.append([hits, locations, below, absent])
    if not layers or not any(r[0] == 0 for r in layers):
        raise ValueError('This study includes an empty layer example')
    return layers


def study():
    models = json.loads((ROOT/'models.json').read_text(encoding='utf8'))
    charts = json.loads((ROOT/'charts.json').read_text(encoding='utf8'))
    if list(charts['highway']) != CLASSES or charts['names'] != VARS:
        raise ValueError('Expected the original display order')
    if len(models['groups']) != 4 or len(models['routes']) != 4:
        raise ValueError('Expected four clusters and four sample routes')
    for i, g in enumerate(models['groups']):
        if not (len(g['profile']) == 7 and g['size'] == len(g['points']) == len(g['bins'])
                and g['shifted'] == sum(k != i for _, _, k in g['points'])):
            raise ValueError('Cluster data disagree')
    layers = read_layers(ROOT/'layers.csv', charts['coverage'])
    return {**models, **charts, 'layers': layers}


def render():
    raw = json.dumps(study(), allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return (ROOT/'viewer.html').read_text(encoding='utf-8').replace('@@STUDY@@', raw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('local.html'))
    args = parser.parse_args()
    if args.out.suffix.lower() != '.html':
        parser.error('Choose a new HTML file')
    page = render()
    with args.out.open('x', encoding='utf-8', newline='\n') as f:
        f.write(page)
    print(f'Open {args.out} in a browser.')

"""All checks in this file use the Python standard library."""
import io
import math
from pathlib import Path
import tempfile
import unittest

from build import ROOT, read_layers, render, study
from summarise import HEADER, spectrum


class StudyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = study()

    def test_projection(self):
        groups = self.d['groups']
        self.assertEqual([g['size'] for g in groups], [48, 47, 60, 45])
        self.assertEqual([g['shifted'] for g in groups], [11, 5, 7, 18])
        self.assertEqual(f"{sum(self.d['variance']):.2%}", '34.19%')
        for g in groups:
            self.assertTrue(all(0 <= b <= 9 for point in g['bins'] for b in point))
            for x, y, nearest in g['points']:
                distances = [math.dist((x, y), a['center']) for a in groups]
                # Projected positions are rounded for publication.
                self.assertLessEqual(distances[nearest], min(distances) + .016)

    def test_profiles(self):
        for j in range(7):
            avg = sum(g['profile'][j] * g['size'] for g in self.d['groups']) / 200
            self.assertLess(abs(avg), .00051)
        self.assertEqual(self.d['filled'], 0)

    def test_paths(self):
        for r in self.d['routes']:
            for col, threshold, left in r['branch']:
                self.assertEqual(r['example'][col] <= threshold, left)
        self.assertEqual([r['first'] == r['forest'] for r in self.d['routes']],
                         [True, True, False, False])

    def test_distributions(self):
        from statistics import median
        cars = {k: [v for v, count in bins for _ in range(count)]
                for k, bins in self.d['highway'].items()}
        self.assertEqual(sum(map(len, cars.values())), 234)
        for name in ('compact', 'midsize'):
            self.assertEqual(median(cars[name]), 27)
        self.assertEqual((max(cars['compact']), max(cars['midsize'])), (44, 32))

    def test_correlations(self):
        m = self.d['correlations']
        self.assertEqual(self.d['samples'], 32)
        for i, row in enumerate(m):
            self.assertEqual(row[i], 1)
            for j, r in enumerate(row):
                self.assertEqual(r, m[j][i])
                self.assertLessEqual(abs(r), 1)
        self.assertAlmostEqual(m[1][4], .88798)

    def test_coverage(self):
        self.assertEqual(self.d['coverage'], dict(rows=1054, sites=1021, visible=999))
        layers = self.d['layers']
        self.assertEqual(len(layers), 2816)
        self.assertEqual(sum(r[0] == 0 for r in layers), 117)
        self.assertEqual([sum(col) for col in zip(*layers)],
                         [2102280, 2043739, 863716, 2068])
        self.assertEqual(layers[372], [1014, 981, 40, 0])
        self.assertEqual(layers[2535], [0, 0, 1054, 0])

    def test_small_sweep(self):
        stream = io.StringIO('t,latitude,longitude,10,2,3,\na,1,2,3,-1,4,\n'
                             'b,1,2,1,,0,\nc,5,2,,0,6,\n')
        rows, coverage = spectrum(stream)
        self.assertEqual(rows, [[1, 0, 0, 2, 1], [2, 2, 2, 1, 0], [3, 2, 1, 0, 1]])
        self.assertEqual(coverage, dict(rows=3, sites=2, visible=2))

    def test_invalid_sweeps(self):
        for s in ('1,1.0\na,1,1,3,4', '1\na,100,10,0', '1\na,1,2,inf', '1\na,2,1'):
            with self.assertRaises(ValueError):
                spectrum(io.StringIO('t,latitude,longitude,' + s))

    def test_count_consistency(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'counts.csv'
            for row in ('2,0,0,2,1', '1,1,2,2,0', '1,0,0,0,0', '1,0,0,-1,4'):
                path.write_text(','.join(HEADER) + '\n' + row, encoding='utf8')
                with self.assertRaises(ValueError):
                    read_layers(path, dict(rows=3, visible=2))

    def test_viewer(self):
        page = render()
        self.assertEqual(page.encode('utf-8'), (ROOT/'explore.html').read_bytes())
        for forbidden in ['@@STUDY@@', 'fetch(', 'https' + '://', 'Country,Year', 'latitude,longitude']:
            self.assertNotIn(forbidden, page)


if __name__ == '__main__':
    unittest.main()

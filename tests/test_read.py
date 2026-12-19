"""python -m unittest discover tests  (needs the shipped weights)"""
import unittest
from pathlib import Path

import cv2
import numpy as np

import boxed_digits
from boxed_digits.cells import split

SAMPLES = np.load(Path(__file__).with_name("samples.npz"))  # 40 digits from the MNIST test set


def box_row(cells, pitch=64, height=76):
    """Printed box row on light paper with dark digits pasted in; None leaves a box empty."""
    paper = np.full((height + 60, pitch * len(cells) + 40), 245, np.uint8)
    y0, x0 = 30, 20
    for i in range(len(cells) + 1):
        cv2.line(paper, (x0 + i * pitch, y0), (x0 + i * pitch, y0 + height), 70, 2)
    for y in (y0, y0 + height):
        cv2.line(paper, (x0, y), (x0 + len(cells) * pitch, y), 70, 2)
    for i, cell in enumerate(cells):
        if cell is not None:
            glyph = 255 - cv2.resize(cell, (54, 54))
            gx, gy = x0 + i * pitch + 5, y0 + 11
            paper[gy:gy + 54, gx:gx + 54] = np.minimum(paper[gy:gy + 54, gx:gx + 54], glyph)
    return paper


class ReaderTest(unittest.TestCase):
    def test_mnist_samples(self):
        got = [d for d, _ in boxed_digits.read_cells(SAMPLES["x"])]
        right = sum(g == str(y) for g, y in zip(got, SAMPLES["y"]))
        self.assertGreaterEqual(right, 39)

    def test_probabilities_sum_to_one(self):
        p = boxed_digits.reader().proba(SAMPLES["x"][:5])
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)


class SplitTest(unittest.TestCase):
    def setUp(self):
        x, y = SAMPLES["x"], SAMPLES["y"]
        self.want = [int(y[i]) for i in range(8)]
        cells = [x[i] for i in range(8)]
        cells.insert(5, None)
        self.paper = box_row(cells)

    def test_finds_every_box_and_the_empty_one(self):
        boxes = split(self.paper)
        self.assertEqual(len(boxes), 9)
        self.assertEqual([i for i, b in enumerate(boxes) if not b.ink], [5])

    def test_reads_the_row(self):
        got = "".join(d.digit or "_" for d in boxed_digits.read(self.paper))
        want = "".join(map(str, self.want))
        self.assertEqual(got, want[:5] + "_" + want[5:])

    def test_blank_page_has_no_boxes(self):
        self.assertEqual(split(np.full((200, 600), 245, np.uint8)), [])


if __name__ == "__main__":
    unittest.main()

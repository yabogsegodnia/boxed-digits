<p align="center"><img src="docs/icon.svg" width="112" alt="boxed-digits icon"></p>

<h1 align="center">boxed-digits</h1>

<p align="center">Reads handwritten digits from the printed box rows on paper forms. A small CNN trained on MNIST, inference in plain NumPy.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT-2b2b2b" alt="MIT">
  <img src="https://img.shields.io/badge/python-3.9%2B-2b2b2b" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/MNIST%20test-99.69%25-e66e14" alt="MNIST test accuracy">
</p>

<p align="center"><img src="docs/demo.png" alt="A box row with ten handwritten digits and what boxed-digits read under each box"></p>

Forms ask for a date, a postcode or an ID number one digit per box. OCR engines read printed text well and handwriting in boxes badly: the box lines get read as ones, a digit that crosses a line is cut in half, and an empty box becomes noise. This package finds the row of boxes first, cuts every box into an MNIST-style 28×28 cell and reads the cells with a CNN.

The digits in the picture above come from the MNIST test set, pasted into a drawn box row. `examples/make_demo.py` builds it, so you can check the result yourself.

## Install

```
pip install git+https://github.com/yabogsegodnia/boxed-digits
```

Runtime dependencies are `numpy` and `opencv-python-headless`. The weights (3.3 MB) ship inside the package. PyTorch is only needed to retrain.

## Use

Crop the image to the field, then:

```
$ boxed-digits read field.png
4081729_35
1.00 1.00 1.00 1.00 1.00 1.00 1.00 - 0.98 1.00
```

`_` is an empty box. The second line is the confidence of each digit. `--json` prints the box coordinates too.

From Python:

```python
import cv2, boxed_digits

gray = cv2.imread("field.png", cv2.IMREAD_GRAYSCALE)
for d in boxed_digits.read(gray):
    print(d.box, d.digit or "empty", round(d.confidence, 2))
```

If you already have 28×28 cells (white ink on black, like MNIST), skip the splitter: `boxed_digits.read_cells(cells)` returns `(digit, confidence)` pairs.

## How it works

1. Binarize with Otsu and keep only long vertical strokes. Box lines survive, handwriting mostly does not.
2. The column profile of those strokes has a peak at every box line. The longest chain of almost evenly spaced peaks is the box row; stray peaks from text do not fit the spacing and drop out.
3. Each box is cut a little wider than its lines. Ink that reaches into the box is kept, so a digit that spills over an edge stays whole, while a stroke from the row above that only touches the border is dropped.
4. The ink is centred by mass and scaled into 20×20 inside 28×28, the same way MNIST was made.
5. The CNN (four 3×3 conv layers, 32 and 64 channels, two dense layers) gives ten probabilities per box.

Inference is about 50 lines of NumPy in `boxed_digits/net.py`. Batch norm is folded into the convolutions at export, and the export script refuses to save weights unless the NumPy output matches PyTorch within 1e-4.

## Accuracy

| Check | Result |
|---|---|
| MNIST test set, 10 000 digits | 99.69% |
| NumPy reader vs PyTorch, max probability difference | 6e-7 |
| Speed, one core | about 5 ms per box, NumPy on a laptop CPU |

<p align="center"><img src="docs/grid.png" width="720" alt="40 MNIST test digits with the digit and confidence the reader gave each one"></p>

Real forms are harder than MNIST: pen width, scanner blur and people who write a 1 with a long flag. Training adds one jittered copy of every digit each epoch (rotation, scale, shear, thicker and thinner strokes) for that reason. If you have labelled cells from your own forms, add them to the training set; that helps more than any change to the network.

## Train it yourself

```
pip install -e ".[train]"
mkdir data   # put the four MNIST idx files here (.gz is fine)
python train/train_mnist.py --data data --epochs 10
python examples/make_demo.py --data data
```

Ten epochs took 53 minutes on 4 CPU threads. The script writes `boxed_digits/weights/mnist_wide.npz` and prints the test accuracy.

## Tests

```
python -m unittest discover tests
```

The tests read 40 MNIST test digits stored in `tests/samples.npz` and a synthetic box row with one empty box.

## Limitations

- One row of boxes per call. Crop to the field first; on a full page the splitter picks the longest evenly spaced row it can find, which may be a table.
- Boxes must be roughly upright. Deskew the scan if the row is tilted by more than a couple of degrees.
- Digits only. Letters in boxes would need another model.

## License

MIT for the code and the weights. The weights and the test samples come from MNIST (Yann LeCun, Corinna Cortes, Christopher J.C. Burges), distributed under CC BY-SA 3.0.

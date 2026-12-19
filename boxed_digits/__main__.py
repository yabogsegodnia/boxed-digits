"""python -m boxed_digits read IMAGE [--min-boxes N] [--json]"""
import argparse
import json
import sys

import cv2

from . import read


def main(argv=None):
    ap = argparse.ArgumentParser(prog="boxed_digits", description="Read handwritten digits in printed boxes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="read the box row in an image")
    r.add_argument("image")
    r.add_argument("--min-boxes", type=int, default=2)
    r.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        sys.exit(f"cannot read image {a.image}")
    digits = read(gray, a.min_boxes)
    if not digits:
        sys.exit("no row of boxes found")
    if a.json:
        print(json.dumps([d.__dict__ for d in digits]))
    else:
        print("".join(d.digit or "_" for d in digits))
        print(" ".join(f"{d.confidence:.2f}" if d.digit else "-" for d in digits))


if __name__ == "__main__":
    main()

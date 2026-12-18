#!/usr/bin/env python3
"""Unlimited-OCR-2 inference on AMD GPUs (ROCm), e.g. Strix Halo / gfx1151.

Companion script for docs/amd-rocm-setup.md. Same usage as the README's
Transformers examples; the only difference is the dash_use_triton=False
config override, which selects the model's non-Triton fallback attention
(the vendored Triton kernel requires tl.make_block_ptr, removed in
Triton 3.9).

Single page:  python infer_rocm.py image.jpg
Multi page:   python infer_rocm.py --pages "doc/page_*.jpg"
"""
import argparse
import glob
import os
import re

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

MODEL = "baidu/Unlimited-OCR-2"


def load_model():
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    # Non-Triton fallback attention: works on any Triton version.
    cfg.dash_use_triton = False
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL,
        config=cfg,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).eval().cuda()
    return tok, model


def page_sort_key(path):
    """Natural sort on the file name only, so doc/2 comes before doc/10."""
    m = re.search(r"\d+", os.path.basename(path))
    return int(m.group(0)) if m else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", nargs="?", help="single page image")
    ap.add_argument("--pages", help="glob of page images, parsed in one request")
    ap.add_argument("--out", default="output", help="output directory")
    args = ap.parse_args()

    if args.pages:
        pages = sorted(glob.glob(args.pages), key=page_sort_key)
        assert pages, f"no pages matched: {args.pages}"
    else:
        assert args.image, "give an image path or --pages GLOB"

    tok, model = load_model()

    if args.pages:
        model.infer_multi(tok, image_files=pages, output_path=args.out,
                          save_results=True)
    else:
        model.infer(tok, image_file=args.image, output_path=args.out,
                    save_results=True)


if __name__ == "__main__":
    main()

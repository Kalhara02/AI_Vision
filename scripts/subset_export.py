"""Cut a COCO export (zip with annotations.json + images/) down to the first or last N images.

The selection uses only the order of the images (labeling order = image id order in the export),
never their content or quality, so numbers computed on the subset stay representative of it.

    docker compose run --rm backend python scripts/subset_export.py data/export.zip data/export_last40.zip --last 40
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--first", type=int)
    g.add_argument("--last", type=int)
    args = ap.parse_args()

    with zipfile.ZipFile(args.src) as zin:
        ann_name = next(n for n in zin.namelist() if n.endswith(".json"))
        coco = json.loads(zin.read(ann_name))
        images = sorted(coco["images"], key=lambda im: im["id"])
        keep = images[: args.first] if args.first else images[-args.last:]
        ids = {im["id"] for im in keep}
        sub = {**coco, "images": keep, "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}
        names = {im["file_name"] for im in keep}
        with zipfile.ZipFile(args.dst, "w", zipfile.ZIP_DEFLATED) as zout:
            zout.writestr(ann_name, json.dumps(sub))
            for n in zin.namelist():
                if n != ann_name and Path(n).name in {Path(x).name for x in names}:
                    zout.writestr(n, zin.read(n))
    which = f"first {args.first}" if args.first else f"last {args.last}"
    print(f"{which} of {len(images)} images: {len(keep)} images, {len(sub['annotations'])} objects -> {args.dst}")


if __name__ == "__main__":
    main()

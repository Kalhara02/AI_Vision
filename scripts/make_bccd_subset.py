"""Third domain, medical: BCCD blood cell images (microscopy) in the same format as the COCO subset.

BCCD (Blood Cell Count and Detection; Shenggan et al., MIT licence) has 364 blood smear images,
640 x 480, with boxes for red blood cells, white blood cells and platelets (Pascal VOC XML). It is a
domain that no part of LabelLoop was designed for, which is the point of the test. Get it with git
(no ZIP download needed):

    git clone https://github.com/Shenggan/BCCD_Dataset data/raw/BCCD_Dataset
    docker compose run --rm backend python scripts/make_bccd_subset.py
    docker compose run --rm backend python eval/generalize.py --data data/bccd --stages calibrate zeroshot trained

The original class codes are renamed to the words a user would type as labels ("RBC" -> "red blood
cell"), because zero-shot suggestions are prompted with the label names. Uses the dataset's own
train / test lists when present (train + val -> pool), otherwise a fixed random split.
Writes data/bccd/{pool,test}.json + images/. Boxes only (no masks), so the SAM stage does not apply.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

NAMES = {"rbc": "red blood cell", "wbc": "white blood cell", "platelets": "platelet"}


def read_voc(xml: Path) -> tuple[dict, list[tuple[str, list[float]]]]:
    root = ET.parse(xml).getroot()
    size = root.find("size")
    w, h = int(float(size.findtext("width"))), int(float(size.findtext("height")))
    objs = []
    for o in root.iter("object"):
        name = NAMES.get(o.findtext("name", "").strip().lower())
        b = o.find("bndbox")
        if name is None or b is None:
            continue
        x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)
        if x1 - x0 > 1 and y1 - y0 > 1:
            objs.append((name, [x0, y0, x1 - x0, y1 - y0]))
    return {"width": w, "height": h}, objs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("data/raw/BCCD_Dataset"))
    ap.add_argument("--out", type=Path, default=Path("data/bccd"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base = next((p for p in args.src.rglob("Annotations") if p.is_dir()), None)
    if base is None:
        raise SystemExit(f"no Annotations folder under {args.src}; clone the repo there first")
    base = base.parent
    img_dir = base / "JPEGImages"
    xmls = sorted(base.joinpath("Annotations").glob("*.xml"))
    lists = base / "ImageSets" / "Main"
    read = lambda n: [l.strip() for l in (lists / f"{n}.txt").read_text().split() if l.strip()]  # noqa: E741,E731
    if (lists / "test.txt").exists() and (lists / "train.txt").exists():
        test_ids = set(read("test"))
        split_of = lambda stem: "test" if stem in test_ids else "pool"  # noqa: E731
        how = "dataset's own test list"
    else:
        stems = [x.stem for x in xmls]
        random.Random(args.seed).shuffle(stems)
        test_ids = set(stems[: len(stems) // 5])
        split_of = lambda stem: "test" if stem in test_ids else "pool"  # noqa: E731
        how = f"random 20% test split, seed {args.seed}"

    cats = [{"id": i + 1, "name": n, "supercategory": "blood cell"} for i, n in enumerate(NAMES.values())]
    cid = {c["name"]: c["id"] for c in cats}
    data = {s: {"info": {"description": f"BCCD ({s}) for LabelLoop, {how}"}, "licenses": [{"name": "MIT"}],
                "categories": cats, "images": [], "annotations": []} for s in ("pool", "test")}
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    ann_id = 1
    for k, xml in enumerate(xmls, 1):
        jpg = next((img_dir / f"{xml.stem}{e}" for e in (".jpg", ".jpeg", ".png") if (img_dir / f"{xml.stem}{e}").exists()), None)
        if jpg is None:
            continue
        size, objs = read_voc(xml)
        if not objs:
            continue
        d = data[split_of(xml.stem)]
        d["images"].append({"id": k, "file_name": jpg.name, **size})
        for name, box in objs:
            d["annotations"].append({"id": ann_id, "image_id": k, "category_id": cid[name], "bbox": box,
                                     "area": box[2] * box[3], "iscrowd": 0})
            ann_id += 1
        dst = args.out / "images" / jpg.name
        if not dst.exists():
            shutil.copy2(jpg, dst)
    for s, d in data.items():
        (args.out / f"{s}.json").write_text(json.dumps(d))
        per = {c["name"]: sum(1 for a in d["annotations"] if a["category_id"] == c["id"]) for c in cats}
        print(f"{s}: {len(d['images'])} images, {len(d['annotations'])} objects {per}  ({how})")


if __name__ == "__main__":
    main()

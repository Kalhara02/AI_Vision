"""Prepare (and optionally upload) the public model and dataset for the submission.

Builds two folders under data/release/ that can be uploaded to Hugging Face as they are:

  data/release/model/    detector_v<k>.pt, its metadata, the training rounds, a model card
                         (README.md) and a stand-alone inference example
  data/release/dataset/  the COCO export from the app (images + annotations) and a dataset card

    # 1. build the folders (the project id is in the app's URL, e.g. #/projects/4)
    docker compose run --rm backend python scripts/prepare_release.py --project 4 --export data/export.zip

    # 2a. upload in the browser: create the repos on huggingface.co and drag the folder contents in
    # 2b. or upload from here, after logging in yourself (the token stays in the Docker volume):
    docker compose run --rm backend huggingface-cli login
    docker compose run --rm backend python scripts/prepare_release.py --project 4 --export data/export.zip \\
        --push-model <user>/frcnn-minneapple-200 --push-dataset <user>/minneapple-assisted-labels

The cards are templates with the numbers this script can read itself (training rounds, image and
object counts) plus the evaluation numbers from the report.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# the backend package lives in backend/app in the repo and in /app/app inside the container
for p in (ROOT / "backend", ROOT):
    sys.path.insert(0, str(p))

LICENSE = "cc-by-nc-sa-3.0"  # MinneApple's licence; check it against the copy in your download
CITATION = """@article{haeni2020minneapple,
  title   = {MinneApple: A Benchmark Dataset for Apple Detection and Segmentation},
  author  = {H{\\"a}ni, Nicolai and Roy, Pravakar and Isler, Volkan},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {5}, number = {2}, pages = {852--858}, year = {2020},
  doi     = {10.1109/LRA.2020.2965061}
}"""

INFERENCE = '''"""Run the LabelLoop apple detector on one image (needs torch, torchvision, pillow)."""
import sys

import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, box_detections_per_img=300)
model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
model.load_state_dict(torch.load("{weights}", map_location="cpu", weights_only=True))
model.eval()

img = Image.open(sys.argv[1]).convert("RGB")
with torch.no_grad():
    out = model([to_tensor(img)])[0]
keep = out["scores"] >= 0.5
for (x1, y1, x2, y2), s in zip(out["boxes"][keep].tolist(), out["scores"][keep].tolist()):
    print(f"apple {{s:.2f}}  x={{x1:.0f}} y={{y1:.0f}} w={{x2 - x1:.0f}} h={{y2 - y1:.0f}}")
'''


COLLECTION_INFERENCE = '''"""Run one of the detectors on an image (needs torch, torchvision, pillow).

    python inference.py apples my_photo.jpg
    python inference.py blood-cells smear.png
"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

folder, image = Path(sys.argv[1]), sys.argv[2]
names = json.loads((folder / "training_meta.json").read_text())["class_names"]
model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, box_detections_per_img=300)
model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, len(names) + 1)
model.load_state_dict(torch.load(next(folder.glob("*.pt")), map_location="cpu", weights_only=True))
model.eval()

with torch.no_grad():
    out = model([to_tensor(Image.open(image).convert("RGB"))])[0]
for (x1, y1, x2, y2), s, l in zip(out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist()):
    if s >= 0.5:
        print(f"{names[l - 1]} {s:.2f}  x={x1:.0f} y={y1:.0f} w={x2 - x1:.0f} h={y2 - y1:.0f}")
'''

DOMAINS = {  # folder -> how to describe it
    "apples": ("Orchard apples", "MinneApple (H\u00e4ni et al., 2020), 512 px crops, MinneApple's own labels",
               "CC BY-NC-SA 3.0 (data)"),
    "blood-cells": ("Blood cell microscopy", "BCCD (Shenggan et al., 2018), the dataset's own split", "MIT (data)"),
    "everyday": ("Everyday scenes", "COCO val2017 subset (Lin et al., 2014), 6 classes", "CC BY 4.0 (annotations)"),
}


def collection_card(entries: list[dict]) -> str:
    rows = "\n".join(
        f"| `{e['folder']}/` | {DOMAINS.get(e['folder'], (e['folder'],))[0]} | {', '.join(e['names'])} | "
        f"{e['n']} | {e['ap50']:.2f} | {e['map']:.2f} | {e['test']} |" for e in entries)
    notes = "\n".join(f"- **{e['folder']}**: {e['note']}" for e in entries if e.get("note"))
    data = "\n".join(f"- `{e['folder']}/`: {DOMAINS.get(e['folder'], ('', e['folder'], ''))[1]}; "
                      f"licence {DOMAINS.get(e['folder'], ('', '', '?'))[2]}" for e in entries)
    return f"""---
license: cc-by-nc-sa-3.0
library_name: pytorch
pipeline_tag: object-detection
tags: [object-detection, faster-rcnn, torchvision, multi-domain, annotation]
---

# Detectors trained with LabelLoop, one per domain

LabelLoop is the general-purpose annotation platform I built for the AI Vision course. Its learning
loop fine-tunes a Faster R-CNN on whatever classes a project defines. These are three models trained
with exactly that code on three very different image domains, to show that the same pipeline works
beyond one dataset. Each folder holds one model; nothing was tuned per domain.

| Folder | Domain | Classes | Training images | AP50 | mAP@[.5:.95] | Test set |
|---|---|---|---|---|---|---|
{rows}

All scores are on held-out test images never used for training (pycocotools, IoU 0.5 for AP50).

- Architecture: torchvision `fasterrcnn_resnet50_fpn_v2`, COCO-pretrained backbone and RPN, new box
  head with one output per class (+ background)
- Training: my own loop (SGD, lr 0.005, momentum 0.9, weight decay 1e-4, step decay at 70%, horizontal
  flip and brightness/contrast jitter, batch 2), CPU only

The full evaluation (learning curves, comparison with zero-shot suggestions, effort saved, failure
analysis) is in the project report linked from the LabelLoop repository.

## How to use

```bash
python inference.py apples my_orchard_photo.jpg
python inference.py blood-cells blood_smear.png
python inference.py everyday street.jpg
```

## Data and licences

{data}

The repository uses the most restrictive of these (CC BY-NC-SA 3.0, from MinneApple) for all files.

## Citations

```bibtex
{CITATION}
@article{{lin2014coco, title={{Microsoft COCO: Common Objects in Context}}, author={{Lin, Tsung-Yi and others}},
  journal={{ECCV}}, year={{2014}}}}
@misc{{bccd2018, title={{BCCD: Blood Cell Count and Detection dataset}}, author={{Shenggan}}, year={{2018}},
  howpublished={{\\url{{https://github.com/Shenggan/BCCD_Dataset}}}}}}
```
"""


def model_card(meta: dict, rounds: list[dict], weights: str, repo: str | None) -> str:
    rows = "\n".join(
        f"| {r['round']} | {r['trigger']} | {r['n_finished']} | {r['n_train']} / {r.get('n_holdout', 0)} | "
        f"{r.get('ap50_previous', float('nan')):.2f} | {r.get('ap50_new', float('nan')):.2f} | "
        f"{'deployed' if r['accepted'] else 'kept old model'} |"
        for r in rounds)
    return f"""---
license: {LICENSE}
library_name: pytorch
pipeline_tag: object-detection
tags: [object-detection, faster-rcnn, torchvision, agriculture, apples, active-learning]
datasets: [{repo or '<user>/minneapple-assisted-labels'}]
---

# OrchardApple detector (Faster R-CNN ResNet-50 FPN v2)

This is the detector that suggests apples inside LabelLoop, the annotation tool I built for the AI
Vision course. It starts from torchvision's COCO weights and is fine-tuned inside the app, in rounds,
on the images the annotator has finished. Each new model is only deployed if it scores at least as
well as the current one on held-out finished images.

- Architecture: `fasterrcnn_resnet50_fpn_v2`, new 2-class box head (background, apple)
- Initialisation: COCO weights from torchvision (`FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1`)
- Training: my own loop (SGD, lr 0.005, momentum 0.9, weight decay 1e-4, step decay at 70%,
  horizontal flip and brightness/contrast jitter, batch 2, 3 trainable backbone stages)
- Data: 512 px crops of MinneApple orchard images, labeled in LabelLoop
- File: `{weights}` (version {meta.get('version', '?')}, {meta.get('epochs', '?')} epochs per round)

## Training rounds inside the app

AP50 of the old and the new model on the same held-out images of that round.

| Round | Trigger | Finished images | Train / held-out | AP50 old | AP50 new | Result |
|---|---|---|---|---|---|---|
{rows}

## Evaluation on the MinneApple test crops

The same training recipe, run offline on 532 held-out MinneApple test crops (pycocotools):

| Training crops | AP50 | mAP@[.5:.95] | AP_small |
|---|---|---|---|
| 0 (COCO model, "apple" class) | 0.43 | 0.20 | 0.20 |
| 25 | 0.68 | 0.31 | 0.30 |
| 100 | 0.76 | 0.37 | 0.36 |
| 200 | 0.77 | 0.38 | 0.37 |

This file (v5) is the model the app trained on my own labels in project 5 and deployed after its guard
checks (rounds above). Scored the same way on the 532 MinneApple test crops it reaches **AP50 0.46,
mAP 0.20** (`eval/eval_app_model.py`), against 0.88 on held-out images labeled by me. The gap is mostly
labeling policy, not model failure: my labels agree with MinneApple's at recall 0.70 and precision 0.61,
and a model trained in the loop learns its annotator, not the benchmark. It also had fewer images (up to
84 crops) and fewer epochs (6) than the offline runs. If you want the best score on MinneApple itself,
train on MinneApple's own labels; if you want a model that labels like this dataset, use this one.

## How to use

```bash
python inference.py my_orchard_photo.jpg
```

## Limitations

- Trained on MinneApple only: mostly red apples, one orchard region, daylight. Yellow-green apples
  are missed far more often (see the failure analysis in the report).
- MinneApple labels only the front tree row and no fallen apples, so the model learned the same
  policy. Apples in background rows count as false positives in the evaluation.
- Small and heavily occluded apples remain the main source of misses.

## Citation

Dataset:

```bibtex
{CITATION}
```

Code: LabelLoop, <https://github.com/<user>/<repo>>
"""


def offline_card(meta: dict, curve: dict, n: int, weights: str, repo: str | None) -> str:
    def row(k):
        r = curve.get(k)
        return f"| {k if k else '0 (COCO model, apple class)'} | {float(r['AP50']):.2f} | {float(r['mAP']):.2f} | {float(r['AP_small']):.2f} |" if r else ""
    table = "\n".join(x for x in (row(k) for k in sorted(curve)) if x)
    return f"""---
license: {LICENSE}
library_name: pytorch
pipeline_tag: object-detection
tags: [object-detection, faster-rcnn, torchvision, agriculture, apples]
datasets: [{repo or '<user>/minneapple-assisted-labels'}]
---

# frcnn-minneapple-200: Faster R-CNN ResNet-50 FPN v2 fine-tuned on MinneApple

A Faster R-CNN fine-tuned with the same training code as LabelLoop, the annotation tool I built for
the AI Vision course, on {n} crops (512 x 512) of the MinneApple training images with MinneApple's own
labels. It is the best of my offline learning-curve models on the MinneApple test crops.

- Architecture: `fasterrcnn_resnet50_fpn_v2`, new 2-class box head (background, apple)
- Initialisation: COCO weights from torchvision (`FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1`)
- Training: my own loop (SGD, lr 0.005, momentum 0.9, weight decay 1e-4, step decay at 70%,
  horizontal flip and brightness/contrast jitter, batch 2, 3 trainable backbone stages),
  {meta.get('epochs', '?')} epochs, seed {meta.get('seed', 0)}, {meta.get('train_seconds', '?')} s on a laptop CPU
- File: `{weights}`

## Evaluation on 532 held-out MinneApple test crops (pycocotools)

| Training crops | AP50 | mAP@[.5:.95] | AP_small |
|---|---|---|---|
{table}

The test crops come from images that were never used for training. The model inside the app (trained
on my own labels during annotation) scores lower on this benchmark (AP50 0.46) because it learned my
labeling policy, not MinneApple's; see the report.

## How to use

```bash
python inference.py my_orchard_photo.jpg
```

## Limitations

- Trained on MinneApple only: mostly red apples, one orchard region, daylight. Yellow-green apples are
  missed far more often.
- MinneApple labels only the front tree row and no fallen apples, so the model learned the same policy.
- Small and heavily occluded apples remain the main source of misses.

## Citation

```bibtex
{CITATION}
```
"""


def dataset_card(coco: dict, model_repo: str | None) -> str:
    n_img, n_ann = len(coco.get("images", [])), len(coco.get("annotations", []))
    return f"""---
license: {LICENSE}
task_categories: [object-detection, image-segmentation]
tags: [agriculture, apples, coco, instance-segmentation]
pretty_name: minneapple-assisted-labels
size_categories: [n<1K]
---

# minneapple-assisted-labels: AI-assisted apple instance labels on MinneApple crops

{n_img} orchard image crops (512 x 512) with **{n_ann} apple instances** as polygons and boxes,
in COCO format. I labeled them with LabelLoop in assisted mode: the app's own detector (fine-tuned
inside the tool on my labels, versions v3 to v5) proposed apples, SAM 2.1 turned clicks into
outlines, and I checked and corrected every object before marking the image done.

## Files

- `annotations.json`: COCO instances (category 1 = apple; `segmentation` polygons, `bbox`, `area`)
- the crops (`*.png`), next to `annotations.json`; each image's `file_name` in the json is its file
  name here, so point any COCO loader's image folder at the repository root

## Source and labeling policy

The images are crops of the MinneApple detection training set (Häni, Roy and Isler, 2020).
Following MinneApple, only apples on the front tree row are labeled; fallen apples on the ground and
apples in background rows are not.

## Quality check against the original MinneApple masks

One-to-one (Hungarian) matching on mask IoU, a match being IoU >= 0.5:

| Metric | Value |
|---|---|
| Recall vs. MinneApple | 0.76 |
| Precision vs. MinneApple | 0.60 |
| Mean mask IoU of matched apples | 0.72 |
| Labeling time | 38 s per crop, 0.42 clicks per apple |

The full analysis of these numbers is in the project report linked from the LabelLoop repository.

## Which crops are included

40 crops of the MinneApple training images, labeled in file-name order. Crops that were too dark,
blurry or mostly ground or sky were skipped before labeling.

## Credit and licence

The images are crops of MinneApple, a public orchard dataset by Nicolai Häni, Pravakar Roy and
Volkan Isler at the University of Minnesota. All the photos are theirs; what I added are the labels,
made with my own tool. The images therefore keep MinneApple's licence ({LICENSE}): free to use for
non-commercial work, with credit, and anything you build from them shares the same terms.

Original dataset: Häni, N., Roy, P. and Isler, V. (2020). MinneApple: A Benchmark Dataset for Apple
Detection and Segmentation. *IEEE Robotics and Automation Letters*, 5(2), 852–858.

For LaTeX:

```bibtex
{CITATION}
```
"""


def push(folder: Path, repo: str, kind: str):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type=kind, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type=kind,
                      commit_message="LabelLoop release")
    print(f"uploaded {folder} -> https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=int, help="project whose latest detector version is released")
    ap.add_argument("--version", type=int, help="detector version (default: latest)")
    ap.add_argument("--collection", nargs="+", metavar="FOLDER=WEIGHTS",
                    help="several models in one repo, e.g. apples=eval/results/models/detector_n200.pt "
                         "blood-cells=eval/results/models/bccd_n50.pt everyday=eval/results/models/coco_sub_n50.pt")
    ap.add_argument("--weights", type=Path, help="release this offline model instead of a project's model, "
                    "e.g. eval/results/models/detector_n200.pt (its .json next to it)")
    ap.add_argument("--export", type=Path, help="export .zip from the app (COCO with images)")
    ap.add_argument("--out", type=Path, default=Path("data/release"))
    ap.add_argument("--push-model", metavar="USER/REPO")
    ap.add_argument("--push-dataset", metavar="USER/REPO")
    args = ap.parse_args()

    if args.collection:
        import csv
        out = args.out / "model"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        curve = {}
        f = Path("eval/results/detector_curve.csv")
        if f.exists():
            curve = {int(r["n_train_images"]): r for r in csv.DictReader(f.open())}
        entries = []
        for item in args.collection:
            folder, path = item.split("=", 1)
            path = Path(path)
            meta = json.loads(path.with_suffix(".json").read_text())
            names = meta.get("class_names") or ["apple"]
            n = int(path.stem.rsplit("_n", 1)[1])
            meta["class_names"] = names
            (out / folder).mkdir()
            shutil.copy2(path, out / folder / f"model_n{n}.pt")
            (out / folder / "training_meta.json").write_text(json.dumps(meta, indent=1))
            if "data" in meta:  # trained by eval/generalize.py
                g = json.loads(Path(f"eval/results/generalize_{meta['data']}.json").read_text())
                m = g["trained"][str(n)]["trained_only"]
                weak = [c for c, b in (meta.get("boxes_per_class") or {}).items() if b < 10]
                missing = [c for c in names if c not in (meta.get("boxes_per_class") or {})]
                e = {"ap50": m["AP50"], "map": m["mAP"],
                     "test": f"{g['dataset']['test_images']} images, {g['dataset']['test_objects']} objects"}
                few = sorted(set(weak) | set(missing))
                if few:
                    e["note"] = (f"only a few training examples of {', '.join(few)} (fewer than 10 boxes), so the model "
                                 f"barely detects them; inside the app these classes keep zero-shot suggestions.")
            else:  # the MinneApple learning-curve model
                r = curve.get(n, {})
                e = {"ap50": float(r.get("AP50", "nan")), "map": float(r.get("mAP", "nan")), "test": "532 crops",
                     "note": "the model inside the app was trained on my own labels instead and scores AP50 0.46 on "
                             "this test set: it learned my labeling policy, not MinneApple's (see the report)."}
            entries.append({**e, "folder": folder, "names": names, "n": n})
            print(f"{folder}: {path.name} -> {out / folder}  classes {names}")
        (out / "inference.py").write_text(COLLECTION_INFERENCE)
        (out / "README.md").write_text(collection_card(entries))
        print(f"collection of {len(entries)} models -> {out}")
        if args.push_model:
            push(out, args.push_model, "model")

    if args.weights is not None and not args.collection:
        import csv
        out = args.out / "model"
        out.mkdir(parents=True, exist_ok=True)
        meta = json.loads(args.weights.with_suffix(".json").read_text())
        n = int(args.weights.stem.split("_n")[1])
        curve = {}
        f = Path("eval/results/detector_curve.csv")
        if f.exists():
            curve = {int(r["n_train_images"]): r for r in csv.DictReader(f.open())}
        weights = f"frcnn_minneapple_n{n}.pt"
        for old in [*out.glob("orchardapple_frcnn_*.pt"), *out.glob("frcnn_minneapple_n*.pt")]:
            old.unlink()
        shutil.copy2(args.weights, out / weights)
        (out / "training_meta.json").write_text(json.dumps(meta, indent=1))
        (out / "inference.py").write_text(INFERENCE.format(weights=weights))
        (out / "README.md").write_text(offline_card(meta, curve, n, weights, args.push_dataset))
        for stale in ("training_rounds.json",):
            (out / stale).unlink(missing_ok=True)
        print(f"offline model n={n} -> {out}  ({(out / weights).stat().st_size / 1e6:.0f} MB)")
        if args.push_model:
            push(out, args.push_model, "model")

    if args.project is not None and args.weights is None and not args.collection:
        from app.config import MODEL_DIR
        src = Path(MODEL_DIR) / f"project_{args.project}"
        versions = sorted(int(p.stem.split("_v")[1]) for p in src.glob("detector_v*.pt"))
        if not versions:
            sys.exit(f"no trained detector in {src}; train at least one round in that project first")
        v = args.version or versions[-1]
        out = args.out / "model"
        out.mkdir(parents=True, exist_ok=True)
        weights = f"orchardapple_frcnn_v{v}.pt"
        shutil.copy2(src / f"detector_v{v}.pt", out / weights)
        meta_f = src / f"detector_v{v}.json"
        meta = json.loads(meta_f.read_text()) if meta_f.exists() else {"version": v}
        (out / "training_meta.json").write_text(json.dumps(meta, indent=1))
        rounds_f = src / "rounds.json"
        rounds = json.loads(rounds_f.read_text()) if rounds_f.exists() else []
        (out / "training_rounds.json").write_text(json.dumps(rounds, indent=1))
        (out / "inference.py").write_text(INFERENCE.format(weights=weights))
        (out / "README.md").write_text(model_card(meta, rounds, weights, args.push_dataset))
        print(f"model v{v} -> {out}  ({(out / weights).stat().st_size / 1e6:.0f} MB)")
        if args.push_model:
            push(out, args.push_model, "model")

    if args.export is not None:
        out = args.out / "dataset"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        with zipfile.ZipFile(args.export) as z:
            z.extractall(out)
        ann = next(iter(sorted(out.rglob("*.json"))), None)
        if ann is None:
            sys.exit("no COCO .json in the export; export as COCO with images")
        coco = json.loads(ann.read_text())
        (out / "README.md").write_text(dataset_card(coco, args.push_model))
        n_files = sum(1 for p in out.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        print(f"dataset: {len(coco['images'])} images ({n_files} image files), "
              f"{len(coco['annotations'])} objects -> {out}")
        if n_files < len(coco["images"]):
            print("WARNING: fewer image files than images in the json; export again with images included")
        if args.push_dataset:
            push(out, args.push_dataset, "dataset")


if __name__ == "__main__":
    main()

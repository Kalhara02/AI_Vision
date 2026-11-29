"""Does the AI help outside orchards? Zero-shot, the learning loop and SAM on a second domain.

Runs the app's own code (app/ml/zeroshot.py, app/ml/detector.py, app/ml/sam.py) on a COCO-format
dataset with several user-chosen classes (by default the COCO subset from scripts/make_coco_subset.py).
Nothing in it is specific to that dataset: point --data at any COCO export, LabelLoop's own included.

    docker compose run --rm backend python eval/generalize.py                 # everything (~2 h on a CPU)
    docker compose run --rm backend python eval/generalize.py --stages calibrate zeroshot
    docker compose run --rm backend python eval/generalize.py --retrain      # train again, keep zero-shot
    docker compose run --rm backend python eval/generalize.py --stages trained --sizes 50 --save-models

Stages (each saved as soon as it finishes, so an interrupted run resumes):
  calibrate choose ZERO_SHOT_MID on the POOL images: the raw OWLv2 score that maximises F1 (IoU 0.5,
            class-aware) becomes the 50% mark of the UI slider. Test images are never used for this.
  zeroshot  OWLv2 prompted with the class names, before any labels      -> mAP, AP50, AP50 per class,
            and precision / recall of what the user sees at the default 50% threshold
  trained   Faster R-CNN fine-tuned on n pool images (all classes)      -> same metrics, per n
            "app" = trained model + zero-shot for classes with < 10 training boxes (what the user sees)
  effort    seconds per image to label every object with a box: manual vs. accepting / fixing /
            deleting suggestions, action times from the user-study logs, for every threshold and two
            manual box costs (study-calibrated lower bound, 7 s from Papadopoulos et al. 2017)
  sam       SAM 2.1 plain mode, NoC protocol on test instances          -> NoC@80/85/90, IoU after 1/3/5 clicks,
                                                                          IoU from a box prompt, per size
Writes eval/results/generalize_<tag>.json (tag = data folder name).
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np

from common import anns_by_image, load_coco, load_rgb, results_dir, size_bucket


def coco_eval(gt_path: Path, dets: list[dict], cat_ids: list[int]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(gt_path))
    out = {"mAP": 0.0, "AP50": 0.0, "AP50_per_class": {}}
    if not dets:
        return out
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    out["mAP"], out["AP50"] = round(float(ev.stats[0]), 4), round(float(ev.stats[1]), 4)
    prec = ev.eval["precision"][0, :, :, 0, 2]  # IoU 0.5, all recalls, per class, all areas, 100 dets
    for k, cid in enumerate(cat_ids):
        p = prec[:, k]
        out["AP50_per_class"][gt.cats[cid]["name"]] = round(float(p[p > -1].mean()) if (p > -1).any() else 0.0, 4)
    return out


def prf_at(dets_by_img: dict[int, list[dict]], gts_by_img: dict[int, list[dict]], thr: float, key: str = "score"):
    """Precision, recall, F1 of the suggestions a user would see at score >= thr (IoU 0.5, class-aware)."""
    from app.ml.metrics import box_iou_xywh

    tp = fp = 0
    n_gt = sum(len(g) for g in gts_by_img.values())
    for iid, ds in dets_by_img.items():
        gts = gts_by_img.get(iid, [])
        used = [False] * len(gts)
        for d in sorted((d for d in ds if d[key] >= thr), key=lambda d: -d[key]):
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if not used[j] and g["category_id"] == d["category_id"]:
                    v = float(box_iou_xywh(np.array([d["bbox"]]), np.array([g["bbox"]]))[0, 0])
                    if v > best:
                        best, bj = v, j
            if best >= 0.5:
                used[bj], tp = True, tp + 1
            else:
                fp += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    return round(p, 4), round(r, 4), round(2 * p * r / (p + r) if p + r else 0.0, 4)


DEFAULT_COSTS = {"object": 1.75, "vertex": 0.76, "accept_all": 1.0, "verify": 0.4, "refine": 1.5, "delete": 0.82}


def load_costs() -> dict:
    """Action times measured from the user study (simulate_annotator.py), defaults otherwise."""
    f = results_dir() / "simulated_effort.json"
    c = dict(DEFAULT_COSTS)
    if f.exists():
        c.update({k: v for k, v in json.loads(f.read_text()).get("costs_seconds", {}).items() if k in c})
    return c


def box_effort(dets_by_img: dict[int, list[dict]] | None, gts_by_img: dict[int, list[dict]], costs: dict,
               thr: float = 0.5, tight: float = 0.75, draw: float | None = None) -> dict:
    """Simulated seconds per image to give every object a correct box (class-aware, IoU >= 0.5).

    manual (dets None): each object = find it and place the first corner (`object`) + drag to the
    second corner (`vertex`). Assisted: read every shown suggestion (`verify`), one Accept all per
    image, delete each wrong one (`delete`), drag one handle on a right one whose IoU < `tight`
    (`refine`), and draw every missed object by hand as above.
    """
    from app.ml.metrics import box_iou_xywh

    draw = draw if draw is not None else costs["object"] + costs["vertex"]
    per_img = []
    for iid, gts in gts_by_img.items():
        if dets_by_img is None:
            per_img.append(len(gts) * draw)
            continue
        shown = sorted((d for d in dets_by_img.get(iid, []) if d["score"] >= thr), key=lambda d: -d["score"])
        used, t = [False] * len(gts), 0.0
        if shown:
            t += costs["accept_all"] + len(shown) * costs["verify"]
        for d in shown:
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if not used[j] and g["category_id"] == d["category_id"]:
                    v = float(box_iou_xywh(np.array([d["bbox"]]), np.array([g["bbox"]]))[0, 0])
                    if v > best:
                        best, bj = v, j
            if best >= 0.5:
                used[bj] = True
                t += costs["refine"] if best < tight else 0.0
            else:
                t += costs["delete"]
        t += (len(gts) - sum(used)) * draw
        per_img.append(t)
    return {"seconds_per_image": round(float(np.mean(per_img)), 2), "threshold": thr}


# Time to draw one box by hand: our participants' polygon clicks give a lower bound (find + 2 corners);
# Papadopoulos et al. (ICCV 2017) measured 7.0 s per box even with their fast "extreme clicking".
DRAW_SECONDS = {"calibrated_from_study": None, "extreme_clicking_7s": 7.0}
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def effort_report(zs_dets: dict, app_dets: dict[int, list[dict]], gt_test: dict, by) -> dict:
    """Seconds per image for manual boxes vs. each assisted strategy, for two manual box costs and
    every confidence threshold: a sensitivity analysis instead of one hand-picked assumption."""
    costs = load_costs()
    strategies = {"zeroshot": zs_dets, **{f"app_n{n}": by(d) for n, d in app_dets.items()}}
    out = {"costs_seconds": costs, "objects_per_image": round(float(np.mean([len(g) for g in gt_test.values()])), 2),
           "draw_seconds": {}, "manual": {}, "default_threshold": {}, "best_threshold": {}, "curves": {}}
    for label, draw in DRAW_SECONDS.items():
        d = draw if draw is not None else costs["object"] + costs["vertex"]
        out["draw_seconds"][label] = round(d, 2)
        manual = box_effort(None, gt_test, costs, draw=d)["seconds_per_image"]
        out["manual"][label] = manual
        for name, dets in strategies.items():
            curve = [(t, box_effort(dets, gt_test, costs, thr=t, draw=d)["seconds_per_image"]) for t in THRESHOLDS]
            out["curves"][f"{name}|{label}"] = curve
            at05 = dict(curve)[0.5]
            best = min(curve, key=lambda c: c[1])
            pct = lambda s: round(100 * (1 - s / manual), 1)  # noqa: E731
            out["default_threshold"][f"{name}|{label}"] = {"seconds": at05, "saved_percent": pct(at05)}
            out["best_threshold"][f"{name}|{label}"] = {"threshold": best[0], "seconds": best[1], "saved_percent": pct(best[1])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/coco_sub"))
    ap.add_argument("--stages", nargs="+", default=["calibrate", "zeroshot", "trained", "effort", "sam"], choices=["calibrate", "zeroshot", "trained", "effort", "sam"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50])
    ap.add_argument("--epochs", type=int, default=6, help="6 = what the app's automatic rounds use")
    ap.add_argument("--retrain", action="store_true", help="drop earlier trained results and train again")
    ap.add_argument("--save-models", action="store_true",
                    help="keep the trained weights in eval/results/models/<data>_n<n>.pt (sizes without one are retrained)")
    ap.add_argument("--calib-images", type=int, default=100, help="pool images used to choose ZERO_SHOT_MID")
    ap.add_argument("--max-objects", type=int, default=300, help="SAM: random test instances")
    ap.add_argument("--min-area", type=int, default=100, help="SAM: skip instances smaller than this (px)")
    ap.add_argument("--max-clicks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from app.ml.detector import MIN_TRAINED_INSTANCES, Sample, TrainConfig, detect, train_detector
    from app.ml.zeroshot import calibrate, zero_shot_service

    out_path = results_dir() / f"generalize_{args.data.name}.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    save = lambda: out_path.write_text(json.dumps(res, indent=1))  # noqa: E731

    test_path, pool = args.data / "test.json", load_coco(args.data / "pool.json")
    test = load_coco(test_path)
    img_dir = args.data / "images"
    cats = test["categories"]
    cat_ids, names = [c["id"] for c in cats], [c["name"] for c in cats]
    res["dataset"] = {"data": str(args.data), "classes": names, "test_images": len(test["images"]),
                      "pool_images": len(pool["images"]),
                      "test_objects": sum(1 for a in test["annotations"] if not a.get("iscrowd"))}
    print(res["dataset"])
    test_imgs = {im["id"]: load_rgb(img_dir / im["file_name"]) for im in test["images"]}
    gt_test = {iid: [a for a in test["annotations"] if a["image_id"] == iid and not a.get("iscrowd")] for iid in test_imgs}

    if "calibrate" in args.stages and "calibrate" not in res:
        pool_ims = pool["images"][: args.calib_images]
        dets, gts, t0 = {}, {}, time.time()
        for k, im in enumerate(pool_ims, 1):
            raw, _ = zero_shot_service.detect(f"pool{im['id']}", load_rgb(img_dir / im["file_name"]), names)
            dets[im["id"]] = [{"category_id": cat_ids[d["query"]], "bbox": d["bbox"], "raw": d["raw"]} for d in raw]
            gts[im["id"]] = [a for a in pool["annotations"] if a["image_id"] == im["id"] and not a.get("iscrowd")]
            if k % 25 == 0:
                print(f"calibration {k}/{len(pool_ims)}  {time.time() - t0:.0f} s", flush=True)
        grid = [round(0.04 + 0.01 * i, 2) for i in range(37)]  # raw thresholds 0.04 .. 0.40
        curve = [(t, *prf_at(dets, gts, t, "raw")) for t in grid]
        best = max(curve, key=lambda c: c[3])
        res["calibrate"] = {"images": len(pool_ims), "best_raw_threshold": best[0], "precision": best[1],
                            "recall": best[2], "f1": best[3], "curve": curve,
                            "note": f"set ZERO_SHOT_MID={best[0]} so the default 50% threshold shows this operating point"}
        save()
        print("calibration", {k: v for k, v in res["calibrate"].items() if k != "curve"})
    mid = res.get("calibrate", {}).get("best_raw_threshold")
    cal = (lambda raw: calibrate(raw, mid)) if mid else calibrate

    by = lambda ds: {iid: [d for d in ds if d["image_id"] == iid] for iid in test_imgs}  # noqa: E731
    dets_file = lambda name: results_dir() / f"generalize_{args.data.name}_{name}.json"  # noqa: E731

    # zero-shot detections for every class, computed once and cached on disk (also the app's fallback)
    zs_dets: dict[int, list[dict]] = {}
    zs_ms = None
    if {"zeroshot", "trained", "effort"} & set(args.stages):
        f = dets_file("zeroshot_dets")
        cached = json.loads(f.read_text()) if f.exists() else {}
        if cached.get("mid") == mid and cached.get("dets"):
            zs_dets, zs_ms = {int(k): v for k, v in cached["dets"].items()}, cached.get("ms")
            print(f"zero-shot detections loaded from {f.name}")
        else:
            t0 = time.time()
            for k, (iid, img) in enumerate(test_imgs.items(), 1):
                raw, _ = zero_shot_service.detect(f"test{iid}", img, names)
                zs_dets[iid] = [{"image_id": iid, "category_id": cat_ids[d["query"]], "bbox": d["bbox"],
                                 "score": cal(d["raw"])} for d in raw]
                if k % 25 == 0:
                    print(f"zero-shot {k}/{len(test_imgs)}  {time.time() - t0:.0f} s", flush=True)
            zs_ms = round((time.time() - t0) * 1000 / max(1, len(test_imgs)))
            f.write_text(json.dumps({"mid": mid, "ms": zs_ms, "dets": zs_dets}))
        zero_shot_service.unload()  # OWLv2 + training together ran out of memory (8 GB)
    if "zeroshot" in args.stages:
        m = coco_eval(test_path, [d for ds in zs_dets.values() for d in ds], cat_ids)
        p, r, f1 = prf_at(zs_dets, gt_test, 0.5)
        res["zeroshot"] = {**m, "model": zero_shot_service.model_id, "ms_per_image": zs_ms,
                           "zero_shot_mid": mid, "at_default_threshold": {"precision": p, "recall": r, "f1": f1}}
        save()
        print("zero-shot", res["zeroshot"])

    if "trained" in args.stages:
        if args.retrain:
            res.pop("trained", None)
        by_img = anns_by_image(pool)
        samples = []
        for im in pool["images"]:
            anns = [a for a in by_img[im["id"]] if not a.get("iscrowd")]
            if anns:
                samples.append(Sample(img_dir / im["file_name"], [a["bbox"] for a in anns], [a["category_id"] for a in anns]))
        random.Random(args.seed).shuffle(samples)
        res.setdefault("trained", {})
        for n in args.sizes:
            model_file = results_dir() / "models" / f"{args.data.name}_n{n}.pt"
            need_model = args.save_models and not model_file.exists()
            if (str(n) in res["trained"] and dets_file(f"app_n{n}").exists() and not need_model) or n > len(samples):
                print(f"skip n={n}")
                continue
            model, meta = train_detector(samples[:n], TrainConfig(epochs=args.epochs, seed=args.seed), class_ids=cat_ids)
            weak = [c for c in cat_ids if meta["boxes_per_class"].get(str(c), 0) < MIN_TRAINED_INSTANCES]
            dets = []
            for iid, img in test_imgs.items():
                for d in detect(model, img, None, 0.05):
                    dets.append({"image_id": iid, "category_id": cat_ids[d["label"] - 1], "bbox": d["bbox"], "score": d["score"]})
            app = [d for d in dets if d["category_id"] not in weak] + \
                  [d for ds in zs_dets.values() for d in ds if d["category_id"] in weak]
            dets_file(f"app_n{n}").write_text(json.dumps({"weak": weak, "dets": app}))
            res["trained"][str(n)] = {"trained_only": coco_eval(test_path, dets, cat_ids),
                                      "app": {**coco_eval(test_path, app, cat_ids),
                                              "at_default_threshold": dict(zip(("precision", "recall", "f1"),
                                                                               prf_at(by(app), gt_test, 0.5)))},
                                      "weak_classes": [names[cat_ids.index(c)] for c in weak],
                                      "boxes_per_class": {names[cat_ids.index(int(c))]: v
                                                          for c, v in meta["boxes_per_class"].items()},
                                      "epochs": args.epochs, "train_seconds": meta["train_seconds"]}
            save()
            print(f"n={n}", json.dumps(res["trained"][str(n)]))
            if args.save_models:
                import torch
                model_file.parent.mkdir(exist_ok=True)
                torch.save(model.state_dict(), model_file)
                model_file.with_suffix(".json").write_text(json.dumps({
                    "class_ids": cat_ids, "class_names": names, "n_images": n, "data": args.data.name,
                    "epochs": args.epochs, "seed": args.seed, "train_seconds": meta["train_seconds"],
                    "boxes_per_class": res["trained"][str(n)]["boxes_per_class"]}, indent=1))
                print(f"saved {model_file}")
            del model, dets, app
            gc.collect()

    if "effort" in args.stages:
        res["effort"] = effort_report(zs_dets, {n: json.loads(dets_file(f"app_n{n}").read_text())["dets"]
                                                for n in sorted(int(k) for k in res.get("trained", {}))
                                                if dets_file(f"app_n{n}").exists()}, gt_test, by)
        save()
        print("effort", json.dumps({k: v for k, v in res["effort"].items() if k != "curves"}, indent=1))

    if "sam" in args.stages:
        from pycocotools.coco import COCO

        from app.ml.sam import SamService
        from sam_noc import THRESHOLDS, run_object, summarize

        sam, gt = SamService(), COCO(str(test_path))
        objs = [a for a in test["annotations"] if not a.get("iscrowd") and a["area"] >= args.min_area]
        random.Random(args.seed).shuffle(objs)
        objs = sorted(objs[: args.max_objects], key=lambda a: a["image_id"])
        rows, t0 = [], time.time()
        for k, a in enumerate(objs, 1):
            m = gt.annToMask(a).astype(bool)
            if not m.any():
                continue
            ious, box_iou, ms = run_object(sam, f"test{a['image_id']}", test_imgs[a["image_id"]], m, "plain", args.max_clicks)
            row = {"ious": ious, "box_iou": box_iou, "ms_per_click": ms, "size": size_bucket(m.sum()),
                   "class": gt.cats[a["category_id"]]["name"]}
            for t in THRESHOLDS:
                kk = int(round(t * 100))
                row[f"noc{kk}"] = next((i + 1 for i, v in enumerate(ious) if v >= t), args.max_clicks)
            rows.append(row)
            if k % 25 == 0:
                print(f"SAM {k}/{len(objs)}  {time.time() - t0:.0f} s", flush=True)
        res["sam"] = {"mode": "plain", "all": summarize(rows, args.max_clicks),
                      **{s: summarize([r for r in rows if r["size"] == s], args.max_clicks) for s in ("small", "medium", "large")},
                      "per_class_noc85": {c: round(float(np.mean([r["noc85"] for r in rows if r["class"] == c])), 2)
                                          for c in names if any(r["class"] == c for r in rows)}}
        save()
        print("SAM", {k: v for k, v in res["sam"]["all"].items() if k != "curve"})

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

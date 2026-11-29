<div align="center">

# 🔁 LabelLoop

**An AI-assisted image annotation platform that learns from every correction you make.**

Upload images, define your own classes, and label with AI suggestions from the very first image.
The more you label, the better the suggestions get.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-one%20command-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-64%20passing-brightgreen)

[![Dataset](https://img.shields.io/badge/🤗%20Dataset-minneapple--assisted--labels-FFD21E)](https://huggingface.co/datasets/Kalhara14/minneapple-assisted-labels)
[![Models](https://img.shields.io/badge/🤗%20Models-multidomain--detectors-FFD21E)](https://huggingface.co/Kalhara14/multidomain-detectors)

![LabelLoop annotation view](docs/screenshot.png)

</div>

---

## 📌 Contents

- [Highlights](#-highlights)
- [Results](#-results)
- [How it works](#-how-it-works)
- [Quick start](#-quick-start)
- [Using LabelLoop](#-using-labelloop)
- [Export formats](#-export-formats)
- [Architecture](#-architecture)
- [Evaluation](#-evaluation)
- [What is ours and what is used](#-what-is-ours-and-what-is-used)
- [Project structure](#-project-structure)
- [Links](#-links)
- [References](#-references)

---

## ✨ Highlights

| | Feature | What it does |
|---|---|---|
| 🎯 | **Zero-shot suggestions** | OWLv2 is prompted with *your* class names ("a photo of a forklift"), so suggestions appear on image one, for any domain, with no training |
| 🔁 | **Learning loop** | Every 20 finished images a Faster R-CNN is fine-tuned on your corrected labels, with one output per project class |
| 🛡️ | **Model guard** | Each new model is tested on held-out images against what you have now. Only a better model is deployed |
| ✂️ | **One-click segmentation** | SAM 2.1: click an object to get its outline, or turn every box into a polygon in one batch |
| 🔍 | **Focus mode** | Re-runs SAM on a zoomed window for tiny objects |
| 🧠 | **Active learning** | After each round, unlabeled images are ranked by model uncertainty and "Next" jumps to the most useful one |
| 📊 | **Live insights** | Time per image (manual vs. assisted), suggestions kept per model version, mAP before and after every round |
| 📦 | **Standard exports** | COCO, YOLO (detection and segmentation) and Pascal VOC, with or without images |

Everything runs locally in our own code. No hosted AI APIs, no existing annotation tool underneath.

---

## 📈 Results

Evaluated on three very different domains with the same pipeline:

| Domain | Dataset | Classes | Trained model | AP50 | mAP |
|---|---|---|---|---|---|
| 🍎 Orchard | MinneApple | apple | 200 images | **0.77** | 0.38 |
| 🩸 Medical microscopy | BCCD | red blood cell, white blood cell, platelet | 50 images | **0.90** | 0.59 |
| 🏙️ Everyday scenes | COCO subset | person, bicycle, car, dog, bottle, chair | 50 images | **0.43** | 0.25 |

**User study** (4 participants, manual vs. assisted, counterbalanced):

| Metric | Result |
|---|---|
| ⏱️ Time per image | **64% less** with AI assistance |
| 😊 System Usability Scale | **82.5** ("excellent" range) |
| 🤖 Simulated annotator (IoU 0.80 target) | **58%** effort saved |

<p align="center">
  <img src="docs/detector_curve.png" width="48%" alt="Detector learning curve">
  <img src="docs/effort_time.png" width="48%" alt="Manual vs assisted time">
</p>

The full analysis is in the [project report](docs/LabelLoop_Report.pdf).

---

## ⚙️ How it works

```mermaid
flowchart LR
    A["📤 Upload images"] --> B["🎯 Zero-shot suggestions<br/>OWLv2 + your class names"]
    B --> C["✍️ You accept, fix or draw<br/>boxes and SAM polygons"]
    C --> D{"20 images done?"}
    D -- no --> B
    D -- yes --> E["🏋️ Fine-tune Faster R-CNN<br/>on your labels"]
    E --> F{"🛡️ Better on<br/>held-out images?"}
    F -- yes --> G["🚀 Deploy new model<br/>+ rank images by uncertainty"]
    F -- no --> H["Keep current model"]
    G --> C
    H --> C
    C --> X["📦 Export COCO / YOLO / VOC"]
```

Classes with fewer than 10 labeled examples, or classes added later, keep getting zero-shot help, so a new class is never left without suggestions.

---

## 🚀 Quick start

**Requirement:** Docker with Compose v2.

```bash
git clone https://github.com/Kalhara02/AI_Vision.git labelloop
cd labelloop
docker compose up --build
```

Open **http://localhost:8080**. That's it.

The first build downloads PyTorch (CPU) and SAM 2, so it takes a few minutes. Model weights download on first use and are cached in the `appdata` volume.

| Option | Command |
|---|---|
| 🖥️ NVIDIA GPU | `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build` |
| 📚 API docs | http://localhost:8000/docs |
| 🧪 Run tests | `make test` |
| 🧹 Wipe all data | `docker compose down -v` |

<details>
<summary><b>Without Docker (development)</b></summary>

```bash
# backend (uses SQLite + ./data by default)
cd backend && pip install -r requirements.txt && uvicorn app.main:app --reload

# frontend (proxies /api to localhost:8000)
cd frontend && npm install && npm run dev      # http://localhost:5173
```

`make test-local` runs the exporter, geometry and ingestion tests on the host (only needs Pillow and NumPy).
</details>

---

## 🖱️ Using LabelLoop

1. **Create a project** with a name and its classes, e.g. `car, truck, bus`.
2. **Upload images** by drag and drop (JPEG, PNG, WebP, TIFF).
3. **Annotate.** Suggestions appear as dashed boxes. Click to accept, right-click to reject, `A` to accept all. Draw boxes (`B`), polygons (`P`) or click objects with the smart tool (`S`). Work is autosaved.
4. **Finish** an image with `Ctrl+Enter`. LabelLoop jumps to the next one and trains in the background.
5. **Export** from the project page.

<details>
<summary><b>⌨️ Keyboard shortcuts</b></summary>

| Key | Action |
|---|---|
| `V` / `B` / `P` / `S` | select, box, polygon, smart (SAM) tool |
| Smart: click / right-click / drag | object point / background point / box prompt, `Enter` accepts |
| click / right-click a dashed box | accept / reject a suggestion |
| `A` | accept all suggestions |
| `R` | boxes to polygons with SAM (selected box, or all) |
| `L` | show or hide suggestion labels |
| `1`-`9` | choose class (re-labels the selected object too) |
| `Enter` | close polygon |
| `Backspace` | remove last polygon point, otherwise delete selected |
| `Delete` | delete selected |
| `Esc` | cancel drawing / deselect |
| `Tab` / `Shift+Tab` | next / previous object |
| `Ctrl+Z` / `Ctrl+Shift+Z` | undo / redo |
| `Ctrl+S` | save now |
| `Ctrl+Enter` | mark done, go to next |
| `←` / `→` | previous / next image |
| `Space`+drag, middle drag | pan |
| wheel, `+` / `-`, `F` | zoom, fit |
| `H` | hide annotations |
| `?` | help overlay |

Polygon editing with the select tool: drag a vertex to move it, click a midpoint to insert one, right-click a vertex to delete it, drag the shape to move it.
</details>

---

## 📦 Export formats

| Format | Contents | Notes |
|---|---|---|
| `coco` | `annotations.json`, `images/` | boxes and polygons, category ids start at 1 |
| `yolo` | `labels/*.txt`, `data.yaml`, `images/` | polygons exported as their bounding box |
| `yolo-seg` | `labels/*.txt`, `data.yaml`, `images/` | boxes exported as 4-point polygons |
| `voc` | `Annotations/*.xml`, `JPEGImages/` | 1-based inclusive integer corners |

Every COCO annotation carries `attributes.source` (`manual`, `sam` or `detector`), so you can see exactly how much of a dataset came from the AI. File names are prefixed with the image id, so two uploads with the same name never collide.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Browser["🌐 Browser"]
        UI["React + TypeScript<br/>Konva canvas"]
    end
    subgraph Frontend["nginx container :8080"]
        NG["static app + /api proxy"]
    end
    subgraph Backend["FastAPI container :8000"]
        API["REST API<br/>projects · images · export · logs"]
        ZS["🎯 OWLv2<br/>zero-shot"]
        DET["🏋️ Faster R-CNN<br/>training loop + guard"]
        SAM["✂️ SAM 2.1<br/>click to segment"]
    end
    DB[("🐘 PostgreSQL<br/>annotations, logs")]
    VOL[("💾 /data volume<br/>images, models")]

    UI --> NG --> API
    API --> ZS
    API --> DET
    API --> SAM
    API --> DB
    API --> VOL
    DET --> VOL
```

- **Frontend:** all geometry is stored in image pixel coordinates and the stage applies zoom and pan, so shapes never drift. Undo and redo live on the client, and a save replaces an image's annotation set in one request.
- **Backend:** uploads are normalised (EXIF rotation baked in, 16-bit TIFFs converted to 8 bit) so what you see is what the model sees.
- **Models:** OWLv2, Faster R-CNN and SAM 2.1 run inside the backend, with caching and memory management so all three fit on a normal laptop CPU.
- **Interaction logging:** every action is logged with a timestamp and the session mode (`manual` or `assisted`). This is the raw data behind the effort numbers, downloadable per project.

**Data model:** `Project` ─< `LabelClass`, `Project` ─< `Image` ─< `Annotation(kind, bbox, points, source, score)`, plus `InteractionEvent(session, mode, event, payload, t)`.

---

## 🔬 Evaluation

All evaluation scripts run inside the backend container and write to `eval/results/`. Details in [`eval/README.md`](eval/README.md) and data preparation in [`scripts/README.md`](scripts/README.md).

| Command | Measures |
|---|---|
| `make eval-detector` | learning curve: pretrained vs. fine-tuned on 25 / 50 / 100 / 200 images |
| `make eval-sam` | SAM plain vs. focus mode: NoC@80/85/90, mIoU per click, ms per click |
| `make eval-sim` | simulated annotator calibrated from real user logs |
| `make eval-al` | active learning: uncertainty vs. random sampling |
| `make eval-effort` | user study: time, clicks and quality, manual vs. assisted |
| `make eval-failures` | failure case galleries for SAM and the detector |
| `make eval-generalize` | COCO subset: zero-shot vs. learning loop vs. SAM |
| `make eval-generalize-bccd` | BCCD blood cells: zero-shot vs. learning loop |

Metrics: COCO mAP via pycocotools, Hungarian matching for quality against ground truth, NoC protocol for interactive segmentation.

---

## 🧩 What is ours and what is used

All application logic, the training pipeline and the model integration are written for this project. Libraries are used only as building blocks. No existing annotation tool is used, forked or wrapped, and no model is called through a hosted API.

| Built for this project | Used as a building block |
|---|---|
| Annotation UI: drawing, editing, vertex tools, undo/redo, shortcuts, autosave | React, Konva / react-konva |
| REST API, data model, image ingestion | FastAPI, SQLAlchemy, Pydantic, PostgreSQL, Pillow, NumPy |
| COCO / YOLO / VOC exporters | Python standard library |
| Interaction logger and effort metrics | |
| SAM integration: encoder cache, click/box prompting, focus mode, mask to polygon, batch box refinement | SAM 2.1 (`sam2`, Meta), `sam2.1-hiera-tiny` weights |
| Zero-shot integration: prompts from project classes, decoding, per-class NMS, score calibration, cache | OWLv2 (`google/owlv2-base-patch16-ensemble`, `transformers`) |
| Multi-class fine-tuning loop (data, label mapping, augmentation, optimiser, schedule, versioning), zero-shot fallback per class | torchvision Faster R-CNN ResNet-50 FPN v2, PyTorch |
| Training rounds: auto trigger, hold-out guard, class-aware mAP50, uncertainty ranking, next-image queue | NumPy |
| Evaluation: learning curve, NoC simulation, simulated annotator, active learning, effort analysis, failure galleries, cross-domain generalization | pycocotools, SciPy, Matplotlib |
| Data preparation (splits, mask to COCO, crops, subsets) | OpenCV, NumPy |

---

## 🗂️ Project structure

```
labelloop/
├── backend/
│   ├── app/
│   │   ├── main.py          FastAPI app
│   │   ├── models.py        database schema
│   │   ├── storage.py       image ingestion (EXIF, 16-bit)
│   │   ├── analytics.py     effort metrics (shared by app and report)
│   │   ├── routers/         projects, images, annotations, logs, export, ai
│   │   ├── ml/              zero-shot (OWLv2), detector + training loop, SAM, metrics
│   │   └── export/          COCO / YOLO / VOC writers
│   └── tests/               64 tests: exporters, geometry, metrics, SAM, zero-shot, API
├── frontend/
│   └── src/
│       ├── components/      ProjectList, ProjectPage, AnnotatePage, AnnotationCanvas, ModelChart
│       └── lib/             API client, logger, undo history, geometry
├── eval/                    evaluation scripts
├── scripts/                 data preparation and Hugging Face release
├── docs/                    report, screenshot, figures
├── docker-compose.yml
├── docker-compose.gpu.yml
└── Makefile
```

---

## 🔗 Links

| | |
|---|---|
| 📄 Report | [docs/LabelLoop_Report.pdf](docs/LabelLoop_Report.pdf) |
| 🎬 Demo video | [Watch the demo](VIDEO_LINK) |
| 🗃️ Exported dataset | [Kalhara14/minneapple-assisted-labels](https://huggingface.co/datasets/Kalhara14/minneapple-assisted-labels) (40 images, 605 labeled apples, COCO format) |
| 🤖 Trained models | [Kalhara14/multidomain-detectors](https://huggingface.co/Kalhara14/multidomain-detectors) (apples, blood cells, everyday scenes) |

---

## 📚 References

- **MinneApple:** N. Häni, P. Roy, V. Isler. MinneApple: A Benchmark Dataset for Apple Detection and Segmentation. IEEE RA-L, 2020.
- **SAM 2:** N. Ravi et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714, 2024.
- **OWLv2:** M. Minderer, A. Gritsenko, N. Houlsby. Scaling Open-Vocabulary Object Detection. NeurIPS 2023.
- **Faster R-CNN:** S. Ren, K. He, R. Girshick, J. Sun. NeurIPS 2015. torchvision v2 weights: Y. Li et al., 2021.
- **COCO:** T.-Y. Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014.
- **BCCD:** Shenggan et al. BCCD: Blood Cell Count and Detection dataset, 2018 (MIT licence). https://github.com/Shenggan/BCCD_Dataset
- **Active learning:** B. Settles. Active Learning Literature Survey. University of Wisconsin-Madison, TR 1648, 2009.
- **Focus view:** X. Chen et al. FocalClick: Towards Practical Interactive Image Segmentation. CVPR 2022.
- **NoC protocol:** K. Sofiiuk, I. Petrov, A. Konushin. Reviving Iterative Training with Mask Guidance for Interactive Segmentation. ICIP 2022.
- **Extreme clicking:** D. P. Papadopoulos et al. Extreme Clicking for Efficient Object Annotation. ICCV 2017.

<div align="center">

Built by **Kalhara Gayam** for the AI Vision course, SRH University Heidelberg, 2026.

</div>

<div align="center">

# ✨ Annova

*Annova = **Ann**otation + **nova** (Latin for "new"): every correction we make gives the model something new to learn.*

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

</div>

---

## 📌 Contents

- [Highlights](#-highlights)
- [Results](#-results)
- [How it works](#-how-it-works)
- [Quick start](#-quick-start)
- [Using Annova](#-using-annova)
- [Export formats](#-export-formats)
- [Architecture](#-architecture)
- [Evaluation](#-evaluation)
- [What is ours and what is used](#-what-is-ours-and-what-is-used)

---

## ✨ Highlights

| | Feature | What it does |
|---|---|---|
| 🎯 | **Zero-shot suggestions** | OWLv2 is prompted with the class names, so suggestions appear on image, for any domain, with no training |
| 🔁 | **Learning loop** | Every 20 finished images a Faster R-CNN is fine-tuned on the corrected labels, with one output per project class |
| 🛡️ | **Model guard** | Each new model is tested on held-out images against what it has now. Only a better model is deployed |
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
| 🍎 Orchard | MinneApple | apples | 200 images | **0.77** | 0.38 |
| 🩸 Medical microscopy | BCCD | red blood cell, white blood cell, platelet | 50 images | **0.90** | 0.59 |
| 🏙️ Everyday scenes | COCO subset | person, bicycle, car, dog, bottle, chair, etc.. | 50 images | **0.43** | 0.25 |

**User study** (4 participants, manual vs. assisted, counterbalanced):

| Metric | Result |
|---|---|
| ⏱️ Time per image | **64% less** with AI assistance |
| 😊 System Usability Scale | **82.5** (well above the 68 benchmark) |
| 🤖 Simulated annotator | **58%** effort saved |

<p align="center">
  <img src="docs/detector_curve.png" width="48%" alt="Detector learning curve">
  <img src="docs/effort_time.png" width="48%" alt="Manual vs assisted time">
</p>

---

## ⚙️ How it works

```mermaid
flowchart LR
    A["📤 Upload images"] --> B["🎯 Zero-shot suggestions<br/>OWLv2 + the class names"]
    B --> C["✍️ We accept, fix or draw<br/>boxes and SAM polygons"]
    C --> D{"20 images done?"}
    D -- no --> B
    D -- yes --> E["🏋️ Fine-tune Faster R-CNN<br/>on the labels"]
    E --> F{"🛡️ Better on<br/>held-out images?"}
    F -- yes --> G["🚀 Deploy new model<br/>+ rank images by uncertainty"]
    F -- no --> H["Keep current model"]
    G --> C
    H --> C
    C --> X["📦 Export COCO / YOLO / VOC"]
```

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

## 🖱️ Using Annova

1. **Create a project** with a name and its classes, e.g. `car, truck, bus`.
2. **Upload images** by drag and drop (JPEG, PNG, WebP, TIFF).
3. **Annotate.** Suggestions appear as dashed boxes. Click to accept, right-click to reject, `A` to accept all. Draw boxes (`B`), polygons (`P`) or click objects with the smart tool (`S`). Work is autosaved.
4. **Finish** an image with `Ctrl+Enter`. Annova jumps to the next one and trains in the background.
5. **Export** from the project page.
---

## 📦 Export formats

| Format | Contents | Notes |
|---|---|---|
| `coco` | `annotations.json`, `images/` | boxes and polygons, category ids start at 1 |
| `yolo` | `labels/*.txt`, `data.yaml`, `images/` | polygons exported as their bounding box |
| `yolo-seg` | `labels/*.txt`, `data.yaml`, `images/` | boxes exported as 4-point polygons |
| `voc` | `Annotations/*.xml`, `JPEGImages/` | 1-based inclusive integer corners |

Every COCO annotation carries `attributes.source` (`manual`, `sam` or `detector`), so we can see exactly how much of a dataset came from the AI. File names are prefixed with the image id, so two uploads with the same name never collide.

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
- **Backend:** uploads are normalised (EXIF rotation baked in, 16-bit TIFFs converted to 8 bit) so what we see is what the model sees.
- **Models:** OWLv2, Faster R-CNN and SAM 2.1 run inside the backend, with caching and memory management so all three fit on a normal laptop CPU.
- **Interaction logging:** every action is logged with a timestamp and the session mode (`manual` or `assisted`). This is the raw data behind the effort numbers, downloadable per project.

**Data model:** `Project` ─< `LabelClass`, `Project` ─< `Image` ─< `Annotation(kind, bbox, points, source, score)`, plus `InteractionEvent(session, mode, event, payload, t)`.

---

## 🔬 Evaluation

All evaluation scripts run inside the backend container and write to `eval/results/`.

See [`eval/README.md`](eval/README.md) for details.

| Command | Measures |
|---|---|
| `make eval-detector` | learning curve: pretrained vs. fine-tuned on 25 / 50 / 100 / 200 images |
| `make eval-sam` | SAM clicks to a good outline (NoC), IoU per click |
| `make eval-sim` | simulated annotator calibrated from real user logs |
| `make eval-al` | active learning: uncertainty vs. random sampling |
| `make eval-effort` | user study: time, clicks and quality, manual vs. assisted |
| `make eval-failures` | failure case galleries |
| `make eval-generalize` | everyday scenes (COCO): zero-shot vs. learning loop vs. SAM |
| `make eval-generalize-bccd` | blood cells (BCCD): zero-shot vs. learning loop |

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

<div align="center">

Built by **Kalhara Gayam** for the AI Vision course, SRH University Heidelberg, 2026.

</div>

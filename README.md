# ORBIT — Robustness to 3D Object Transformations in Humans and DNNs

Code and data for the paper **"Robustness to 3D Object Transformations in Humans and
Image-Based Deep Neural Networks"** (CCN 2025). ORBIT benchmarks humans and a large zoo of
deep neural networks on recognizing objects undergoing identity-preserving 3D
transformations — translation, scaling, and rotation.

📄 **Paper:** https://openreview.net/forum?id=C8q5hu7WH7

## Abstract

Recent work at the intersection of psychology, neuroscience, and computer vision has
advocated for the use of more realistic visual tasks in modeling human vision. While deep
neural networks have become leading models of the primate visual system, their behavior at
recognizing objects under identity-preserving 3D transformations — such as translation,
scaling, and rotation — has not been thoroughly compared to humans. In this study, we
evaluate both humans and models on their ability to recognize objects undergoing such
transformations.

## Repository structure

```
ORBIT/
├── main.py                  # CLI entry point: run model evaluations (via python-fire)
├── output.py                # OutputHandler: load / query / store results
├── util.py                  # datasets, model loading, metrics
├── constants.py             # paths, class maps, and the model catalog (PLOT_MODELS)
├── plotter.py               # plotting helpers
├── models_zoo/              # 160+ pretrained models (registry + wrappers)
├── constant_files/          # ImageNet / ObjectNet class mappings
├── data/
│   ├── tdw/hval/            # TDW stimulus images (6 transformations × 16 classes)
│   └── assets/              # per-class icon images used by the figures
├── outputs/
│   └── model_performances/  # precomputed per-model results + human data (*.f feather files)
├── requirements.txt
└── run.sh                   # example evaluation commands
```

## Installation

```bash
pip install -r requirements.txt
```

A few models need optional extras (CLIP, diffusers, etc.); see the commented section at the
bottom of [requirements.txt](requirements.txt).

## Data

Everything needed to reproduce the analyses ships with the repository:

- **Stimuli** — `data/tdw/hval/` contains the rendered TDW images for the 6 transformations,
  each spanning the 16 object categories.
- **Human behavioral data** — de-identified, in `outputs/model_performances/participants.f`
  (keyed by study `ParticipantID`; no direct identifiers).
- **Precomputed model results** — one feather file per model in
  `outputs/model_performances/` (e.g. `resnet50.f`, `clipB16.f`, …).

### Available transformations

| Augmentation key            | Description                |
| --------------------------- | -------------------------- |
| `hval/scale`                | Object scaling             |
| `hval/object_translation`   | Object translation         |
| `hval/background_change`    | Background context change  |
| `hval/object_rotation_x`    | Rotation around the X-axis |
| `hval/object_rotation_y`    | Rotation around the Y-axis |
| `hval/object_rotation_z`    | Rotation around the Z-axis |

### Result schema

Model and human result frames share these columns: `model_name`, `augmentation`,
`image_class`, `image_name`, `model_name3d`, `predictions`, `correctness`,
`correctness_top5`. Human (`participants`) rows additionally carry `participantID`,
`reaction_time`, `trial_idx`, and `block_idx`.

## Quickstart

### Load and query results

```python
from output import OutputHandler

handler = OutputHandler()

# Load specific result files by name (omit the .f extension); "participants" is the human data.
handler.load_all_csvs(["resnet50", "vit_base_patch16_224", "participants"])
# (or load every file in outputs/model_performances/ with handler.load_all_csv())

# query() matches each keyword with == ; pass a list for an OR over values.
df = handler.query(
    model_name=["resnet50", "vit_base_patch16_224", "participants"],
    augmentation=["hval/object_rotation_x", "hval/object_rotation_y", "hval/object_rotation_z"],
)

# Accuracy on the rotation tasks, by model
print(df.groupby("model_name")["correctness"].mean())
```

### Load the human behavioral data

The de-identified human responses live in `outputs/model_performances/participants.f` and can
be loaded directly as a DataFrame:

```python
from output import OutputHandler

handler = OutputHandler()
participants = handler.get_participants()   # reads outputs/model_performances/participants.f

print(participants["participantID"].nunique(), "participants")
print(participants.columns.tolist())

# Mean accuracy per transformation, across participants
print(participants.groupby("augmentation")["correctness"].mean())
```

### Load a model

```python
from util import load_model
from models_zoo import list_models

# Names available via the registry (also see the PLOT_MODELS catalog in constants.py):
print(list_models("pytorch"))

model = load_model("resnet50")
preprocess = model.get_preprocess_transforms()   # torchvision-style transform
logits = model.forward_batch(batch)              # batch: preprocessed image tensor
```

### Run an evaluation

Evaluations are driven through `main.py` (powered by [python-fire](https://github.com/google/python-fire)).
Results are written to `outputs/model_performances/<model>.f`.

```bash
# Evaluate a couple of models on the X-axis rotation set
python main.py evaluate --dataset=object_rotation_x --models='["resnet50", "alexnet"]'
```

See [run.sh](run.sh) for the full set of transformations used in the paper.

## Citation

If you use this code or data in your research, please cite:

```bibtex
@inproceedings{al-tahan2025robustness,
    title     = {Robustness to 3D Object Transformations in Humans and Image-Based Deep Neural Networks},
    author    = {Haider Al-Tahan and Farzad Shayanfar and Ehsan Tousi and Marieke Mur},
    booktitle = {8th Annual Conference on Cognitive Computational Neuroscience},
    year      = {2025},
    url       = {https://openreview.net/forum?id=C8q5hu7WH7}
}
```

## Contact

For questions about the code or data, please open an issue in this repository.

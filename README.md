# PanelVQA: Robust Structured Reading of Instrument Panels

PanelVQA is a fully synthetic computer-vision benchmark for structured reading of instrument and control panels. Each image contains a mixture of analog gauges, seven-segment digital displays, LED rows, and toggle switches. Each row asks a question about a specific panel image.

The challenge is designed so solvers must read visual evidence from the image rather than rely on majority answers or fixed coordinates. The hidden test set includes domain shift such as occlusion, compression artifacts, perspective warp, novel palettes, and denser layouts.

## Repository Contents

```text
data/
  traces.json              # raw render traces for all panels
  images/                  # 1200 raw panel PNGs
generate_data.py           # deterministic synthetic data generator
dataset_description.md     # Eris dataset description
challenge/
  problem.md               # Eris problem description
  prepare.py               # Eris prepare(raw, public, private)
  grade.py                 # Eris grade(submission, answers)
  config.yaml              # score direction and submission schema
  rubrics.yaml             # challenge rubrics
reference_solution.py      # classical CV reference solver
baselines.py               # naive baseline examples
LICENSE                    # CC0 1.0
```

## Eris Upload Summary

Dataset title:

```text
PanelVQA: Robust Structured Reading of Instrument Panels
```

Challenge title:

```text
PanelVQA: Robust Structured Reading of Instrument Panels
```

Difficulty:

```text
Hard
```

Domain:

```text
Computer Vision
```

Tags:

```text
image, multimodal, computer-vision, feature-engineering, from-scratch
```

Score configuration:

```text
Direction: maximize
Minimum: 0
Maximum: 1
```

Submission columns:

```text
qa_id, answer
```

License:

```text
CC0 1.0 Public Domain
```

## Raw Data for Eris

For the Eris dataset upload, use the ZIP file created outside this GitHub folder:

```text
../panelvqa-raw-platform.zip
```

That ZIP contains:

```text
traces.json
images/
generate_dataset.py
```

Do not upload the older `panelvqa-raw.zip` from the original working folder because it contains an extra `raw/` parent directory.

## Reproducing the Raw Data

The current data is already committed under `data/`. To regenerate it from scratch:

```bash
python generate_data.py --out data --n_train 600 --n_test 600 --seed 7
```

Expected raw data:

- `data/traces.json`
- `data/images/`
- 1,200 PNG images

## Running the Eris Prepare Script Locally

From this repository root:

```bash
python - <<'PY'
from pathlib import Path
import importlib.util

spec = importlib.util.spec_from_file_location("prepare_mod", "challenge/prepare.py")
prepare_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_mod)

prepare_mod.prepare(Path("data"), Path("public"), Path("private"))
PY
```

Expected prepared files:

- `public/qa_train.csv`
- `public/qa_test.csv`
- `public/sample_submission.csv`
- `public/train_images/`
- `public/test_images/`
- `public/traces_train.json`
- `private/answers.csv`

Expected prepared counts:

- Train QA rows: 5,502
- Test QA rows: 5,492
- Train images: 600
- Test images: 600

## Scoring

The grader returns a single float in `[0, 1]`.

```python
score = 0.6 * macro_accuracy_over_question_types + 0.4 * worst_group_accuracy
```

Malformed submissions return `0.0` rather than raising an exception. This is intentional so every submitted CSV receives a numeric score.

Local verification:

- Constant fallback sample score: about `0.047`
- Naive random and majority baselines: low scores
- Classical reference solution: about `0.49` on public/private reports

The intended agent score band is roughly `0.25` to `0.55` for non-trivial attempts: scoreable but not solved. Agents that only use the fallback should score near zero, while a practical visual-reading solution should land in the middle band.

## Minimal Scoreable Submission

```python
from pathlib import Path
import pandas as pd

public = Path("./dataset/public")
working = Path("./working")
working.mkdir(parents=True, exist_ok=True)

test = pd.read_csv(public / "qa_test.csv")
submission = pd.DataFrame({
    "qa_id": test["qa_id"],
    "answer": "no",
})
submission.to_csv(working / "submission.csv", index=False)
```

This fallback is intentionally weak, but it guarantees the grader can return a score.

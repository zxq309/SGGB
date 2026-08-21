# Research modifications: SGGB, CDG, and DAS

This repository extends stock Ultralytics 8.4.80 / YOLO26 with three training-time controls. All controls default to zero, which preserves the stock detector path.

## Recommended configuration

The submitted paper recommends **SGGB with cosine decay only**:

```bash
export SGGB_LAMBDA=0.5
export SGGB_SCHEDULE=cosine
export CDG_BETA=0.0
export DAS_W=0.0
```

CDG and DAS are included as controlled negative ablations. They are not part of the best method.

## Implementation map

| Mechanism | Environment variable | Default | Main implementation |
|---|---|---:|---|
| SGGB gradient bridge | `SGGB_LAMBDA` | `0.0` | `ultralytics/nn/modules/head.py` |
| SGGB schedule | `SGGB_SCHEDULE` | empty | `ultralytics/nn/modules/head.py`, `ultralytics/engine/trainer.py` |
| CDG deconfliction | `CDG_BETA` | `0.0` | `ultralytics/utils/cdg.py` |
| DAS supervision | `DAS_W` | `0.0` | `ultralytics/utils/loss.py` |

For a shared feature `x`, SGGB sends the o2o head

```text
x_tilde = stopgrad(x) + lambda * (x - stopgrad(x))
```

The forward value is unchanged. During backpropagation, the o2o contribution reaching shared features is scaled by `lambda`. In evaluation mode the bridge is forced closed, so inference uses the unchanged stock graph.

## Verification

```bash
pytest -q tests/test_cdg_math.py tests/test_cdg_gradflow.py
```

The suite contains six mathematical/unit tests, three gradient-flow integration tests, and two schedule endpoint cases. It checks the all-switches-off baseline, SGGB gradient reopening, exact schedule closure at the final epoch, CDG projection behavior, and CDG bypass when SGGB is disabled.

For trained weights, use the mechanism probe:

```bash
python gradflow_probe.py \
  --weights runs/detect/<run>/weights/best.pt \
  --data configs/tinyperson.yaml \
  --imgsz 1280 --lam 0.5 --device 0
```

## Scope of the submitted study

- 34 training runs, about 200 GPU hours
- TinyPerson, HERIDAL, and AFO
- Input sizes 640, 1280, and 1920
- Three seeds for key configurations
- No added parameters or inference cost
- Largest official height-bin gain: +0.020 AP50 on Tiny1 (`h < 10 px`)
- Maximum reported variance reduction: 58%

The paper also reports limitations: a small AP regression on large objects and shared failures on bright scree and sun-glitter water. These results are retained in the README rather than omitted.

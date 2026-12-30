# SSL_MIM_dBOT (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.feature_embedding` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **fail**, seed repeats 0/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Status: S validation failed.** In our short first-pass check this model did not converge, or did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - probe not above random-init
- linear-probe top-1 (36 classes): **0.5165** (reference: 0.5374)
- Training loss, first 10 % -> last 10 % of steps: 0.16104 -> 0.03603
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it converge

Have you trained this model successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings (learning rate, schedule, batch size, number of steps) or code changes that made it converge,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36 (pre-training unlabelled; linear probe on the 36 classes) |
| Verdict | **fail** - probe not above random-init |
| Metric | linear-probe top-1 (36 classes) = **0.5165** (reference: chance / trivial baseline = 0.5374) |
| Training loss, first 10 % → last 10 % | 0.16104 → 0.03603 |
| Compute | 0.033 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 0/4 pass |

![training loss](results/curve.png)

## Notes

dBOT (Liu et al. 2022): MIM with bootstrapped teachers - 3 stages; stage 1 teacher = a randomly initialised encoder, each later teacher = the previous student, the student re-initialised each stage; target = teacher's layer-normalised full-image features at masked patches (random mask 65 %); pre-training 4000 steps x 128 crops; probe on 26716 / 6699 crops; loss-decrease rule applied within stage 3 (losses restart per stage); seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ssl_mim_b.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ssl_mim_b.py --model dbot
python - <<'EOF'
import json; print(json.load(open("runs/sslb_dbot/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.

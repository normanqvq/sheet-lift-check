# sheet-lift-check

A machine pulls the protective film off a sheet of **prepreg** (resin-impregnated fibre, the raw
material of composite parts), starting at one corner. One fixed monochrome camera looks at that corner.
This program answers a single question from the picture:
**did the film corner lift, or does the machine have to pull again?**

![Synthetic examples with the program's answers](docs/demo.png)

*Synthetic pictures, drawn by the code in this repository. Green answers are right, the red one is a known failure.*

## The error that matters

| | program says OK | program says NG |
| --- | --- | --- |
| **film lifted** | right | costs one extra pull |
| **film did not lift** | **must not happen** | right |

The two errors are not equally bad, so the program has three internal answers: `success`, `fail` and
`unsure`. Only `success` becomes OK. Weak evidence, an unreadable picture, a wrong configuration and a
timeout all end in NG.

## How it works

**Rules decide.** For white film (`src/wr/cornergap.py`):

1. Fit the two straight edges of the sheet near the corner, to sub-pixel level.
2. Walk along both edges and measure how wide the uncovered darker layer is between the sheet edge and the film edge.
3. Accept only if the gaps are wide and long enough *and* can be confirmed to be the sheet layer: fine texture, an
   unlit layer with the sheet edge still visible, or an even grey band against white paper. A shadow or a dark object
   can be just as dark. One open edge is enough only if the configuration allows it (the dark example does).
4. If the corner may be anywhere in an area, judge many placements and combine them. By default in the example
   configuration, one placement that clearly sees attached film blocks an OK.

Thin transparent film needs a different rule (`src/wr/thinfilm.py`): the layer is visible through attached film, so it
looks for the reflections of creases instead of a gap. A third module compares a picture from before with one from
after the pull (`src/wr/peelcheck.py`).

**Small networks assist.** They are tiny patch classifiers (3x3 convolutions and ReLU), trained in PyTorch, exported to
ONNX and run with OpenCV only:

| network | what it may do | if its file is missing or damaged |
| --- | --- | --- |
| `film.onnx` | fill in a gap width where the layer is brightly lit; the rules still check the result | rules decide alone |
| `paper.onnx`, `thin.onnx` | second key: turn an OK into NG, never the other way | the OK is refused |

**A larger model was compared, not deployed.** `scripts/train/seg_compare.py` trains a small segmentation head on a
frozen DINOv2 ViT-S/14 and compares it with a patch network from scratch, a fine-tuned ResNet-18 and the rules, holding
out one day at a time. Models, settings and pass criteria of the first round were fixed before its first run; the area
limit of the second round was chosen after the first and fixed before the new pictures were seen. The results are
[below](#larger-models-against-the-rules). It needs `timm`,
which is not a dependency: `uv run --with timm python scripts/train/seg_compare.py ...`.

## Results on real pictures

Pictures from the production cameras, labelled one by one at full resolution. They are confidential and not in this
repository, so these numbers cannot be reproduced from it. The first table was measured with the code and the example
configurations published here: rules only, one picture per decision.

| pictures | not lifted, judged OK (**must be 0**) | lifted, judged NG (one extra pull) |
| --- | --- | --- |
| white film, **never seen before** (29) | **0 of 13** | 6 of 16 |
| white film, used to develop the rules (133) | 0 of 41 | 12 of 92 |
| thin film, never seen before (11) | no such picture | 2 of 11 |

How to read it:

- **Only the never-seen rows say something about new pictures.** They were all taken on one day, and labelled before the
  program was run on them. The rules were tuned on the pictures of the second row, which also contains a few repeated
  shots; 3 more pictures were too unclear to label, and the program answered NG to all 3.
- **0 of 13 is a small sample:** the true rate could still be as high as about 20 % (95 % confidence). 12 of the 13 were
  taken before the pull and the last one shows a hand holding the film. A pull that really failed in the final set-up is
  not among them, because there was no such picture. This is the biggest gap in the evidence.
- **In the never-seen white-film pictures, the misses came with the background.** With white paper behind the sheet, as in
  the final set-up, all 9 lifted corners were found. Without it 6 of 7 were answered `unsure`, which counts as NG.
- **Wrong OKs in front of white paper are untested on real pictures:** no not-lifted picture in either white-film row has
  the paper along both edges.
- With the trained networks added, the never-seen rows stay the same and the second row has 10 misses instead of 12,
  still with 0 wrong OKs.

### Larger models against the rules

60 of the white-film pictures above, 26 not lifted (18 of them taken before the pull) and 34 lifted. Each trained model was scored on a day it had not seen;
a range covers three random seeds. Outline quality is the median IoU of the uncovered layer on the 34
lifted pictures, without the pixels that were marked as undecidable.

| | not lifted, judged lifted | lifted, judged not lifted | outline quality |
| --- | --- | --- | --- |
| rules with the small networks | **0 of 26** | 10 of 34 | |
| small patch network, trained from scratch | 20 to 22 | 0 | 0.82 to 0.85 |
| ResNet-18, fine-tuned | 5 to 7 | 0 | |
| frozen DINOv2 ViT-S/14, classification head | 3 to 4 | 0 | |
| frozen DINOv2 ViT-S/14, segmentation head | 8 to 9 | 0 | **0.98** |

Two more variants with a linear head on DINOv2 are left out; they were wrong on 5 to 7 and 12 to 14 of the 26.

The DINOv2 segmentation head outlines the layer best by far, but it failed the criterion that was set first: no
not-lifted picture may be judged lifted. On the 8 not-lifted pictures taken after the pull it was wrong on 6 or 7. So the
rules stayed. The comparison favours the rules: they were tuned on these same pictures, and one of their small networks
was trained on some of them.

In a second round, with a larger area limit, it made no error on 19 never-seen pictures (10 not lifted, 9 lifted).
Neither did the rules or the other models scored, and all 10 were taken before the pull, so this round settles nothing.

## Try it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```bash
uv sync
uv run python examples/demo.py                       # draws the picture above into runs/demo
uv run python scripts/onsite/lift_check.py --selftest
uv run pytest -q                                     # the full suite takes a while, about 20 minutes on one core
```

On your own pictures:

```bash
uv run python scripts/onsite/lift_check.py --config station.json before.png after.png
# prints OK (exit code 0) or NG (1: not lifted or not sure, 2: no decision possible, reason on stderr)
```

`station.json` starts as a copy of `scripts/onsite/corner_dark_example.json`. Its pixel ranges and limits belong to one
camera position; they have to be measured again for any other.

## What is in here

| path | content |
| --- | --- |
| `src/wr/` | the checks, plus synthetic top views (`synth`), sheet pose (`pose2d`), camera calibration (`calib`) and a classical detector for the lifted tip (`tipdet`) |
| `scripts/onsite/` | the stand-alone tools: only numpy and OpenCV, Python 3.8+, no installation. They carry copies of three modules from `src/wr`; a test keeps them identical |
| `scripts/train/` | labels, training, validation by held-out groups, ONNX export, the DINOv2 comparison |
| `tests/` | the tests and the generators of the synthetic scenes (`corner_world.py`, `thin_world.py`) |

## Limits

- **There are few real-picture results, and the never-seen ones come from a single day** (see
  [above](#results-on-real-pictures)). Everything you can run in this repository uses synthetic pictures: they show that
  the code does what it says, not how well it works on a real machine.
- **One picture cannot settle every case.** A hard-edged dark band right outside the sheet, or a dark object lying
  exactly on the corner, can look like an uncovered layer and give a wrong OK. The known cases are listed at the top of
  `cornergap.py`, and many of them are kept as tests that are expected to fail (`xfail`), so that they stay visible.
- Several thresholds were chosen by looking at pictures from one station, not fitted on a large data set.

## Not included

This is the cleaned public export of a private repository, developed from October to December 2026 in about 490 commits.
The work was done for a company's production machine, so the commit history stays private for confidentiality:
it contains internal notes and details of the equipment.

The camera pictures, anything made from them (crops, labels, plots), the trained networks and the camera and machine
interface are not published. `selftest_film.onnx` was trained on synthetic pictures only and must not judge real ones.

The code comments and the messages of the tools are in Chinese, because the people who operate them read Chinese. The
text at the top of each module is in English.

## License

[Apache-2.0](LICENSE). Pretrained DINOv2 and ResNet-18 weights are not part of this repository; `timm` and `torchvision`
download them when the training scripts run.

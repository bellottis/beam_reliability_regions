# Reliability regions for position-based beam prediction

A beam predictor that maps the position of a user to a ranking of the base-station beams lets the user sweep only its top-$k$
beams instead of all of them. This project studies **where that reduced sweep can be trusted**: the reliability region
$\{x : \mathbb P(\text{best beam among the top } k \mid x) \ge p_R\}$, estimated from the confidence of the predictor and calibrated
with **Learn then Test (LTT)**, so that its risk is guaranteed whatever the quality of the predictor. It covers a fixed $k$, an
adaptive number of beams per position, and a ray-traced street canyon (Sionna RT) in which the truth is known, so that the
outage of the guarantee, the true risk and the overlap with the true region can be measured.

## Contents

| folder | what |
|---|---|
| `reliability/report/` | the report (LaTeX) and its figures |
| `reliability/ltt_sionna_*.ipynb` | LTT on the street canyon: fixed $k = 3$ and $5$, training density $\sigma = 25$ and $40$ m, adaptive $k$ |
| `reliability/scripts/` | reproduction scripts for every table and figure of the report; see its `README.md` |
| `reliability/synthetic/` | the Sionna scene, the power maps and the training of the predictor (`powermap_nn.py`) |
| `reliability/*.ipynb`, `*.py` | earlier studies on DeepMIMO data |

## Dependency on Position-Beam-Prediction

The predictor is trained with the code of
[jmoraispk/Position-Beam-Prediction](https://github.com/jmoraispk/Position-Beam-Prediction) (`train_test_func.py`), and the
early DeepMIMO studies use its data (`Gathered_data_DEV`). That repository is **not** part of this one. To run the parts that
train a network:

1. clone it: `git clone https://github.com/jmoraispk/Position-Beam-Prediction`;
2. either put it next to this repository, as a folder named `Position-Beam-Prediction`, or set the environment variable
   `POSITION_BEAM_REPO` to its folder (see `reliability/original_repo.py`).

The calibration notebooks and most scripts only read the saved runs and do not need it.

## Data

The runs of the street canyon (power maps, trained networks, calibration outputs) are read from `~/Downloads/powermap_canyon_v2`,
or from the folder given by the environment variable `POWERMAP_DATA`. `reliability/scripts/README.md` lists the order in which
to regenerate everything.

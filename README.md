# nanograd-trm: Tiny Recursive Models for CHICKEN Scheme

An implementation of the Tiny Recursive Model (TRM) from
Jolicoeur-Martineau, "Less is More: Recursive Reasoning with Tiny
Networks" (2025), built on the [nanograd](https://github.com/iraikov/nanograd)
deep learning framework.

A TRM is a small network applied over and over to its own latent state.
Each pass refines a latent reasoning state z and an answer y, and a
halting head decides when the answer is good enough. The target
application here is a Sudoku solver that spends more steps on harder
puzzles: 4x4 for debugging, 6x6 Shidoku, and 9x9 Sudoku-Extreme.

## Features

- **Paper recursion**: latent recursion (n steps), deep recursion (T cycles, the first T - 1 without gradients) and deep supervision (N_sup steps)
- **Two networks**: MLP-Mixer or self-attention with RoPE, both with SwiGLU feed-forward layers
- **Adaptive halting**: a halting head trained to predict whether the current answer is correct
- **Training**: AdamW, warmup and cosine decay, gradient clipping, EMA of parameters, checkpoints in CBOR
- **Health checks**: update ratios, effective ranks, recursion gain, and early detection of collapsed runs
- **Sudoku tools**: solver, generator with difficulty bands, augmentation by symmetries, CSV reader
- **Analysis**: correlation of halting steps with puzzle difficulty, halting calibration, reasoning traces

## Installation

nanograd-trm requires CHICKEN 6.

```bash
chicken-install nanograd-trm
```

Run the tests with:

```bash
chicken-install -test
```

Set `OPENBLAS_NUM_THREADS=1` for training, evaluation and tests. OpenBLAS
otherwise starts one thread per core for every small matrix product,
which makes the run slower.

## Quick Start

### Solving and generating puzzles

```scheme
(import nanograd-trm-sudoku)

(define puzzle
  (string->sudoku-grid shape-9x9
                       "53..7.... 6..195... .98....6.
                        8...6...3 4..8.3..1 7...2...6
                        .6....28. ...419..5 ....8..79"))

(let-values (((solution nodes) (sudoku-solve puzzle)))
  (print (sudoku-grid->string solution))
  (print "search nodes: " nodes))

;; 40 reproducible 6x6 puzzles that take 1 to 10 search nodes
(define shidoku
  (generate-sudoku-dataset shape-6x6 40 seed: 2026 min-nodes: 1 max-nodes: 10))
```

### Training a small TRM

```scheme
(import (srfi 1) nanograd-spec nanograd-trm nanograd-trm-train nanograd-trm-sudoku)

(define train (sudoku-dataset->trm-examples (generate-sudoku-dataset shape-4x4 64 seed: 1)))
(define test  (sudoku-dataset->trm-examples (generate-sudoku-dataset shape-4x4 16 seed: 2)))

(define config
  (make-trm-config (sudoku-vocab-size shape-4x4) (sudoku-shape-cells shape-4x4)
                   hidden-dim: 32 n-layers: 1 n: 2 T: 2 n-sup: 2 multiple-of: 8))

(define model   (make-trm config rng: (make-rng 3)))
(define trainer (make-trm-trainer model learning-rate: 3e-3 warmup-steps: 5))

;; One batch runs deep supervision: one optimizer step per supervision step
(do ((b 0 (+ b 1))) ((= b 20))
  (trm-train-batch! trainer (take (drop train (* 16 (modulo b 4))) 16)))

;; Evaluate with the EMA parameters
(define result (trm-evaluate model test vars: (trainer-eval-vars trainer)))
(print "exact accuracy: " (alist-ref 'exact-accuracy result))
(print "halting steps: " (alist-ref 'halt-steps result))
```

See `examples/example-sudoku.scm` for a longer walk-through.

## Architecture

### Modules

- **`nanograd-trm`**: the model, its configuration, and the paper recursion (`trm-latent-recursion`, `trm-deep-recursion`)
- **`nanograd-trm-train`**: deep-supervision training, evaluation, and checkpoints
- **`nanograd-trm-am`**: the compiled supervision step and deep recursion (the `'am` backend)
- **`nanograd-trm-health`**: health measures for early training and a watch for collapsed runs
- **`nanograd-trm-sudoku`**: grids, solver, generator, augmentation, token encoding, datasets
- **`nanograd-trm-analysis`**: evaluation on Sudoku puzzles, halting reports, reasoning traces
- **`nanograd-gradient-detach`**: `detach`, frozen parameter views, and iteration patterns
- **`nanograd-ema`**: exponential moving average of parameters
- **`nanograd-self-supervised-losses`**: consistency and smoothness losses on the latent states

### Design principles

1. **Explicit parameters**: the recursion network is a function of a parameter list, `(net params z)`, so the same parameters serve live and frozen passes
2. **Frozen views**: cycles without gradients run on views that share data with the live parameters and need no refresh after an update
3. **Deep supervision as the outer loop**: each supervision step runs a full deep recursion, a backward pass and an optimizer step, and passes detached (y, z) to the next step
4. **Strict first**: every feature is built and checked on eager tensors before it is ported to the compiled backend

## API Overview

### Model

```scheme
(make-trm-config vocab-size seq-len
                 #:key (hidden-dim 512) (n-layers 2) (n 6) (T 3) (n-sup 16)
                       (network 'mixer)       ; or 'attention
                       (dtype 'f32) (n-heads 8) (expansion 4)
                       (multiple-of 256) (residual-scale 1.0))

(make-trm config #:key rng)       ; a model with fresh parameters
(trm-parameter-count config)      ; number of trainable parameters
```

### Training

```scheme
(make-trm-trainer model
                  #:key (learning-rate 1e-4) (warmup-steps 0) (total-steps #f)
                        (weight-decay 1.0) (max-grad-norm 1.0) (ema-decay 0.999)
                        (halt-loss-weight 1.0)
                        (lambda-consistency 0.0) (lambda-smoothness 0.0)
                        (backend 'strict)    ; or 'am
                        (device #f)          ; a device: train there (backend 'am)
                        (fused-update #t))   ; the update inside each step's call

(trm-train-batch! trainer examples)          ; one batch; returns a record per step
(trm-evaluate model examples #:key vars)     ; accuracy and halting steps
(trainer-sync! trainer)                      ; device state to the host tensors
(trm-evaluate model examples #:key backend arrays)
                                             ; on device arrays, such as
                                             ; (trainer-eval-arrays trainer)
```

With `device:`, the parameters, the optimizer moments, the EMA and the
states of a batch stay on the device for the whole run. Clipping, the
AdamW step and the EMA update run there, inside the supervision step's
own call, so the gradients never leave the device (`fused-update: #f`
runs them as a separate call; so does a gradient monitor, which needs
the gradients). Each supervision step reads back only the halting values
and the scalars of its record. The device can be the host device, or a GPU device of an
application that loads a GPU backend (the `array-morphisms-gpu` egg).
nanograd-trm itself does not depend on that egg.

### Sudoku

```scheme
shape-4x4 shape-6x6 shape-9x9
(string->sudoku-grid shape text)             ; '.' or '0' for a blank
(sudoku-solve grid)                          ; solution and search nodes
(generate-sudoku-dataset shape count #:key seed min-nodes max-nodes)
(random-sudoku-transform shape rng)          ; a random symmetry
(sudoku-puzzle->trm-example puzzle)          ; tokens, targets and mask
(read-sudoku-csv file shape #:key limit)     ; Sudoku-Extreme layout
(write-sudoku-dataset file dataset)
(read-sudoku-dataset file)
```

## Experiments

The `experiments/` directory holds command-line scripts. Settings are
given as `key=value`, and each run writes logs and checkpoints to a
directory under `runs/`.

```bash
OPENBLAS_NUM_THREADS=1 csi -s experiments/sudoku-train.scm out=runs/NAME key=value ...
```

- `sudoku-train.scm`: train a TRM, with logs, checkpoints and resume
- `sudoku-analyze.scm`: report on a trained model, with per-puzzle tables and traces
- `sudoku-plot.scm`: figure of halting steps against puzzle difficulty (gnuplot)
- `sudoku-traces.scm`: figure of reasoning traces, cells shaded by confidence (gnuplot)
- `collapse-label.scm`, `collapse-analyze.scm`, `collapse-decompose.scm`: study runs that collapse early
- `show-log.scm`: print a `.tsv` log as aligned columns

The header comment of each script lists its settings.

For `backend=am`, also set `MALLOC_MMAP_THRESHOLD_=131072` so that freed
buffers return to the system. `device=cuda` or `device=opencl` (with
`backend=am`) trains on a GPU device; it loads the `array-morphisms-gpu`
egg only then.

## Limitations

- Without the `array-morphisms-gpu` egg, CPU only
- Each batch size of the compiled backend is compiled once on first use, which takes one to three minutes at 6x6 and 9x9

## License

LGPLv3 - see LICENSE file for details.

## Acknowledgments

- Alexia Jolicoeur-Martineau, "Less is More: Recursive Reasoning with Tiny Networks" (2025)
- [nanograd](https://github.com/iraikov/nanograd): the framework this project is built on

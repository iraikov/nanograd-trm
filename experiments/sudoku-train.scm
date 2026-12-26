;;;; sudoku-train.scm - train a TRM on generated Sudoku puzzles
;;;
;;; Usage (from the project directory, after chicken-install):
;;;
;;;   OPENBLAS_NUM_THREADS=1 csi -s experiments/sudoku-train.scm out=runs/NAME key=value ...
;;;
;;; Settings are given as key=value; values are read as Scheme data
;;; (numbers, #t/#f, symbols), and out is a directory name.  The run
;;; writes into OUT:
;;;
;;;   settings.scm        the settings used
;;;   train.cbor          the training puzzles (sudoku dataset file)
;;;   test.cbor           the held-out puzzles
;;;   log.tsv             one line per batch: losses, accuracy, learning
;;;                       rate, seconds, and the gradients before clipping
;;;                       over the batch's supervision steps (mean and
;;;                       largest global L2 norm, largest single value,
;;;                       and the issues found by the health check)
;;;   eval.tsv            one line per evaluation
;;;   grads.tsv           at each evaluation (and diagnosis), the gradient
;;;                       norms of every parameter in each supervision
;;;                       step of that batch
;;;   states.tsv          at the same batches, for each supervision step:
;;;                       root mean squares of the answer and latent
;;;                       states y and z passed on, of their deviations
;;;                       from the batch mean (0: they ignore the puzzle),
;;;                       and of their change in the step
;;;   gain.tsv            at the start and at each evaluation (and
;;;                       diagnosis), the
;;;                       sensitivity of the recursion to its input after
;;;                       each supervision step (trm-recursion-gain, EMA
;;;                       parameters, the first 16 training puzzles)
;;;   steps.tsv           one line per supervision step of every batch:
;;;                       problems taking part, fraction solved (the
;;;                       halting target), problems halting, halting
;;;                       problems that are solved, the halting loss, and
;;;                       the consistency and smoothness losses (0 when
;;;                       their weights are 0)
;;;   checkpoint.cbor     the trainer, the batch count and the data
;;;                       generator's state, written every checkpoint-every
;;;                       batches and at the end
;;;   checkpoint-B.cbor   the same after batch B, kept for every B in the
;;;                       list checkpoint-keep (default #f: none)
;;;
;;; The .tsv files are tab-separated, with a header line; show one as
;;; aligned columns with
;;;
;;;   csi -s experiments/show-log.scm OUT/log.tsv last=20
;;;
;;; Running again with the same OUT resumes from checkpoint.cbor with the
;;; settings of settings.scm; only batches, total-steps, eval-every,
;;; checkpoint-every, diagnose-every, target, target-set, halt-threshold
;;; and backend may be given again, to extend or stop the run.  halt-threshold (default 0.5) only changes evaluation: a
;;; puzzle counts as halted at the first step whose halting probability
;;; exceeds it.  Training always halts at probability 0.5 (q > 0).
;;; When a setting is given more than once, the last value counts.
;;;
;;; The learning rate rises linearly over warmup optimizer steps and then
;;; follows a cosine down to 0 at total-steps.  total-steps=auto (the
;;; default) sets it to batches x n-sup, written as a number into
;;; settings.scm.  A batch takes one optimizer step per supervision step
;;; and runs until all of its puzzles have halted, so it usually takes
;;; nearly n-sup steps and the decay ends close to the last batch.
;;; total-steps=#f keeps the learning rate constant after warmup.  A run
;;; extended with a larger batches keeps its decay and so continues at the
;;; final learning rate, 0, unless total-steps is given again: the cosine
;;; is then recomputed over the new total-steps from the step reached
;;; (total-steps=auto: the new batches x n-sup), as if the run had been
;;; started with that length.  The step count, optimizer state and EMA are
;;; kept, and settings.scm keeps the values of the first start.
;;;
;;; The gradients of every supervision step go to a gradient monitor of
;;; nanograd-diagnostics, which checks them for exploding, vanishing and
;;; unbalanced gradients and keeps their recent history.  Parameter
;;; gradients cover only the last cycle of each deep recursion; the
;;; recursion gain in gain.tsv covers the whole recursion.
;;; diagnose-every=K also writes grads.tsv, states.tsv and gain.tsv every
;;; K batches between evaluations, to follow the first batches closely.
;;; The network normalizes after each sublayer, so the root mean squares
;;; of y and z stay near 1; their spread and change are the informative
;;; columns.
;;;
;;; Difficulty: with node-bands=(B1 B2 ...), an increasing list of lower
;;; bounds on the solver node count, the training and held-out sets each
;;; take equal shares from the bands [B1, B2 - 1], [B2, B3 - 1], ..., [Bk,
;;; no bound] (generate-stratified-sudoku-dataset).  Minimal 6x6 puzzles
;;; mostly take a single node, so node-bands=(1 2 3 5) puts far more hard
;;; puzzles into both sets than plain generation does.  node-bands cannot
;;; be combined with train-givens.
;;;
;;; Puzzles from files: train-csv=PATH takes the first train-size puzzles
;;; of a CSV file in the Sudoku-Extreme layout (columns question and
;;; answer) as the training set, and test-csv=PATH the first test-size
;;; puzzles of such a file that are not training puzzles as the held-out
;;; set.  Either may be combined with generated puzzles for the other.
;;;
;;; Each epoch the training puzzles are shuffled and cut into batches;
;;; with augment=#t every puzzle of a batch is given a fresh random
;;; validity-preserving transformation.  The held-out puzzles never equal
;;; a training puzzle.  Evaluation uses the EMA parameters and runs all
;;; N_sup steps; it scores only the blank cells.  With target=X the run
;;; stops at the first evaluation whose exact accuracy on the set named
;;; by target-set (test or train) reaches X.
;;;
;;; Backend: backend=am runs each supervision step and each evaluation
;;; as a compiled program (nanograd-trm-am) instead of on strict tensors
;;; (backend=strict, the default).  The results agree up to rounding,
;;; and a step is several times faster, but every batch size compiles
;;; once on first use (one to three minutes at 6x6 and 9x9): training
;;; batches run padded to powers of two up to batch, and evaluation runs
;;; chunks of 64 puzzles and the remainder.  Given again on resuming, it
;;; switches the backend of the run from there on; the checkpoint keeps
;;; the choice.
;;;
;;; Device: device=cuda or device=opencl trains on that GPU device
;;; (backend=am is needed as well).  The parameters, the optimizer
;;; moments, the EMA and the states of a batch stay on the device; each
;;; supervision step reads back only the halting values and the scalars
;;; of its record, and evaluation runs on the EMA parameters there.  The
;;; GPU backend (the array-morphisms-gpu egg) is loaded only then.  A
;;; device run needs max-update-ratio=#f while the bound would act
;;; (before max-update-ratio-steps), and health=#f.  gradient-monitor=#f
;;; leaves out the gradient monitor, whose health check otherwise copies
;;; every step's gradients to the host (log.tsv then shows - for the
;;; gradients' largest value and issues, and grads.tsv is not written).
;;; device may be given again on resuming, to move a run to or from a
;;; device.
;;;
;;; Health: health=#t probes the live model on a fixed set of training
;;; puzzles (the first probe-size, unaugmented) and writes per batch, up to
;;; health-until and then every diagnose-every batches (and at batch 0 of
;;; a new run):
;;;
;;;   early.tsv           the cross-entropy and training y-spread of the
;;;                       batch; the update ratios ||dW|| / ||W|| of the
;;;                       parameters over the batch's optimizer steps
;;;                       (min, median and max of the per-parameter means,
;;;                       and the parameter with the largest); the effective
;;;                       ranks of y and z across the probe puzzles and the
;;;                       probe gain after the first and the last
;;;                       supervision step; the sensitivities of one latent
;;;                       recursion to z and to x and their ratio, from the
;;;                       initial states and from those before the last
;;;                       step; the effective rank of the embedding table;
;;;                       the status (healthy, warning, collapsed) with its
;;;                       reasons; the ranks and gains of every step; and
;;;                       the processor seconds the probe took
;;;   updates.tsv         the mean and largest update ratio of every
;;;                       parameter over the batch
;;;   sublayers.tsv       every sublayer-every recorded batch, the spread
;;;                       across 16 probe puzzles of the output of each
;;;                       part of the network (MLP-Mixer networks)
;;;
;;; See nanograd-trm-health for the definitions.  The probe runs on the
;;; run's backend; with backend=am it compiles two functions for the
;;; probe's size.  A status other than healthy is printed; the run goes on.
;;;
;;; Loss and halting: cross-entropy=stablemax trains with stablemax
;;; probabilities instead of softmax (as the TRM reference code does for
;;; Sudoku).  halt-exploration=P holds a puzzle that would halt back with
;;; probability P to a random minimum step from 2 to n-sup;
;;; halt-exploration-rule=per-step (the default, the reference rule) draws
;;; that minimum anew at every step, per-problem once per puzzle and batch.
;;; A run whose settings.scm predates halt-exploration-rule used
;;; per-problem and keeps it when resumed or forked.  See make-trm-trainer.
;;;
;;; Updates: learning-rate-scales=((PREFIX FACTOR) ...) multiplies the
;;; learning rate of every parameter whose path starts with PREFIX, a
;;; string such as "q-head" or "lm-head" (factor 0 freezes it);
;;; max-update-ratio=R scales down any update larger than R times its
;;; parameter's norm, with max-update-ratio-steps=N during the first N
;;; optimizer steps only (N #f: during all steps).  By default updates are
;;; bounded at 0.002 during the first 400 steps, which keeps large or fast
;;; settings from collapsing early; max-update-ratio=#f turns the bound
;;; off.  A run whose settings.scm predates these settings ran without the
;;; bound and keeps it off when resumed or forked.  ce-loss-weight=W weights the cross-entropy in the
;;; loss (backend=strict only).  See make-trm-trainer.
;;;
;;; Forks: from=PATH starts a new run in OUT from the checkpoint PATH of
;;; another run (for example runs/A/checkpoint-4.cbor), with that run's
;;; settings and puzzles (copied into OUT) and its data generator, so
;;; that a fork given no other setting repeats the original run's
;;; batches.  Besides the settings that may change on resuming, a fork
;;; may change learning-rate, weight-decay, halt-loss-weight,
;;; learning-rate-scales, max-update-ratio, max-update-ratio-steps and
;;; ce-loss-weight, which then
;;; apply from the fork's first batch on; learning-rate scales the whole
;;; schedule.  The log files start at the batch after the checkpoint;
;;; gain.tsv and early.tsv also hold the checkpoint's own batch.
;;;
;;; Collapse: a run whose mean cross-entropy stays at the plateau of the
;;; uniform distribution over the digits, ln k for k digits, for
;;; collapse-warning batches in a row gets a warning; after
;;; collapse-patience batches in a row (#f: never) it is taken as
;;; collapsed: it saves its checkpoint, writes collapsed.txt with the
;;; batch, the stretch at the plateau and the settings that most often
;;; prevent it, and exits with status 2.  Runs that learn slowly can stay
;;; at the plateau for more than a hundred batches before they leave it.
;;; On resuming, the count starts again.
;;;
;;; OpenBLAS starts one thread per core for every matrix product, which
;;; for matrices this small costs far more than it saves; run with
;;; OPENBLAS_NUM_THREADS=1.

(import scheme
        (chicken base)
        (chicken file)
        (chicken format)
        (chicken io)
        (chicken pathname)
        (chicken port)
        (chicken process-context)
        (chicken string)
        (chicken time)
        (srfi 1)
        (srfi 69)
        matchable
        (only nanograd-spec make-rng rng-uniform rng-state rng-from-state vars-params
              tree-paths path->string)
        (only nanograd-diagnostics make-gradient-monitor diagnose-training)
        (only tabular writer)
        yasos
        nanograd-trm
        nanograd-trm-train
        nanograd-trm-sudoku
        nanograd-trm-analysis
        nanograd-trm-health
        (only array-morphisms-blas-exec register-blas-backend!)
        (only array-morphisms-blas-egg-backend make-blas-egg-backend)
        (only array-morphisms-activation-exec register-activation-backend!)
        (only array-morphisms-crunch-activations make-crunch-activation-backend)
        (only array-morphisms-crunch-codegen register-crunch-codegen-backend!)
        (only array-morphisms-device-array device-bytes-text))

;;; ==================================================================
;;; Settings
;;; ==================================================================

(define default-settings
  '((size . 4)                  ; 4, 6 or 9
    (train-size . 1000)
    (test-size . 200)
    (train-seed . 1)
    (test-seed . 2)
    (min-givens . 0)            ; held-out puzzles: blank cells down to this many givens
    (train-givens . #f)         ; list of min-givens levels mixed in the training set
    (node-bands . #f)           ; lower bounds of solver-node bands, equal shares in both sets
    (train-csv . #f)            ; CSV file of training puzzles (the first train-size), or #f
    (test-csv . #f)             ; CSV file of held-out puzzles (the first test-size), or #f
    (augment . #t)
    (hidden-dim . 64)
    (n-layers . 2)
    (n . 6)
    (T . 3)
    (n-sup . 8)
    (network . mixer)
    (multiple-of . 8)
    (residual-scale . 1.0)      ; sublayer output projections at initialization: factor or auto
    (calibration-target . 10.0) ; recursion gain aimed at by residual-scale=auto
    (calibration-step . last)   ; the supervision step it is measured after: a number or last
    (dtype . f32)
    (model-seed . 0)
    (data-seed . 3)
    (batch . 32)
    (batches . 1000)
    (learning-rate . 1e-3)
    (warmup . 100)
    (total-steps . auto)        ; optimizer steps of the cosine decay; auto: batches x n-sup; #f: constant
    (weight-decay . 0.1)
    (ema . 0.999)
    (halt-loss-weight . 1.0)
    (halt-exploration . 0.1)    ; probability of a random minimum halting step
    (halt-exploration-rule . per-step) ; per-step (reference) or per-problem: when it is drawn
    (cross-entropy . softmax)   ; softmax or stablemax probabilities in the cross-entropy
    (explore-seed . 4)
    (lambda-consistency . 0.0)  ; weight of the consistency loss on the z history
    (lambda-smoothness . 0.0)   ; weight of the smoothness loss on the z history
    (backend . strict)          ; strict, or am: compiled supervision steps and evaluation
    (device . #f)               ; #f (host), cuda or opencl: train on that GPU device (backend am)
    (gradient-monitor . #t)     ; check every step's gradients (on a device: copies them to the host)
    (eval-every . 100)
    (eval-train . 256)          ; training puzzles evaluated (unaugmented)
    (checkpoint-every . 100)
    (diagnose-every . #f)       ; gradients, states and gain also every this many batches
    (target . #f)
    (target-set . test)
    (halt-threshold . 0.5)      ; evaluation: halt at halting probability above this
    (health . #f)               ; probe the early training dynamics (early.tsv)
    (health-until . 100)        ; probe every batch up to this one, then every diagnose-every
    (probe-size . 32)           ; probe puzzles: the first this many training puzzles
    (sublayer-every . 5)        ; sublayer spreads every this many probed batches
    (learning-rate-scales . ()) ; list of (prefix factor): learning-rate factors by parameter
    (max-update-ratio . 0.002)  ; largest update as a fraction of its parameter's norm (#f: none)
    (max-update-ratio-steps . 400) ; bound the updates for this many optimizer steps only (#f: all)
    (ce-loss-weight . 1.0)      ; weight of the cross-entropy in the loss (strict backend only)
    (checkpoint-keep . #f)      ; list of batches whose checkpoints are kept
    (from . #f)                 ; checkpoint of another run that this run starts from
    (collapse-warning . 25)     ; warn after this many batches in a row at the plateau
    (collapse-patience . 250))) ; stop after this many (#f: never)

(define (parse-arguments args)
  (map (lambda (arg)
         (let ((i (substring-index "=" arg)))
           (unless i (error "arguments are key=value" arg))
           (let ((key (string->symbol (substring arg 0 i)))
                 (value (substring arg (+ i 1))))
             (cons key (if (memq key '(out train-csv test-csv from))
                           value
                           (with-input-from-string value read))))))
       args))

;; Newest first, so that the last of repeated settings wins.
(define arguments (reverse (parse-arguments (command-line-arguments))))

(define out-dir
  (or (alist-ref 'out arguments)
      (error "give the output directory as out=DIR")))

(define (out-file name) (make-pathname out-dir name))

(define resuming? (file-exists? (out-file "checkpoint.cbor")))

;; The checkpoint a new run starts from, and the directory of its run.
(define from (and (not resuming?) (alist-ref 'from arguments)))
(define from-dir (and from (pathname-directory from)))
(define forking? (and from #t))

;; Settings whose default turns on a change to training, with the
;; values of runs started before they existed.
(define settings-before-default
  '((max-update-ratio . #f) (max-update-ratio-steps . #f) (halt-exploration-rule . per-problem)))

;; Settings that may change when a run is resumed.
(define resumable-settings
  '(batches total-steps eval-every checkpoint-every diagnose-every target target-set
    halt-threshold backend device gradient-monitor health health-until probe-size sublayer-every
    checkpoint-keep collapse-warning collapse-patience))

;; Settings that a fork may change as well, with the names of the
;; trainer settings they override.
(define fork-settings
  '((learning-rate . learning-rate) (weight-decay . weight-decay)
    (halt-loss-weight . halt-loss-weight) (learning-rate-scales . learning-rate-scales)
    (max-update-ratio . max-update-ratio) (max-update-ratio-steps . max-update-ratio-steps)
    (ce-loss-weight . ce-loss-weight)))

(define settings
  (let ((given (if resuming?
                   (alist-delete 'from (alist-delete 'out arguments))
                   (alist-delete 'out arguments))))
    (for-each (lambda (p)
                (unless (assq (car p) default-settings)
                  (error "unknown setting" (car p)))
                ;; A fork resumed with its own command gives from again.
                (when (and resuming? (not (memq (car p) resumable-settings))
                           (not (eq? (car p) 'from)))
                  (error "only these settings can change on resuming" resumable-settings))
                (when (and forking? (not (memq (car p) resumable-settings))
                           (not (assq (car p) fork-settings)) (not (eq? (car p) 'from)))
                  (error "only these settings can change in a fork"
                         (append resumable-settings (map car fork-settings)))))
              given)
    (let ((base (cond (resuming? (with-input-from-file (out-file "settings.scm") read))
                      (forking? (alist-update 'from #f
                                              (with-input-from-file
                                                  (make-pathname from-dir "settings.scm")
                                                read)))
                      (else default-settings))))
      ;; Settings added after a run started take their default values,
      ;; except those that change training, which take the values the run
      ;; trained with.
      (let ((merged (map (lambda (p) (or (assq (car p) given) p))
                         (append base
                                 (map (lambda (p)
                                        (or (and (or resuming? forking?)
                                                 (assq (car p) settings-before-default))
                                            p))
                                      (remove (lambda (p) (assq (car p) base))
                                              default-settings))))))
        ;; A new run fixes the length of its decay; a resumed run keeps
        ;; the one in its checkpoint.
        (if (and (not resuming?) (not forking?) (eq? (alist-ref 'total-steps merged) 'auto))
            (alist-update 'total-steps
                          (* (alist-ref 'batches merged) (alist-ref 'n-sup merged))
                          merged)
            merged)))))

(define (setting key) (alist-ref key settings))

(unless (memq (setting 'device) '(#f cuda opencl))
  (error "device must be #f, cuda or opencl" (setting 'device)))
(when (and (setting 'device) (setting 'health))
  (error "health=#t probes the model on the host after every update, which a device run does not support; give health=#f"))
(when (and (setting 'device) (not resuming?) (not forking?) (not (eq? (setting 'backend) 'am)))
  (error "device needs backend=am"))

;; The GPU device of a device run, with its backend registered.  The GPU
;; egg is loaded only here, so that host runs do not need it.
(define device
  (and (setting 'device)
       (begin
         (eval '(import (only array-morphisms-gpu-device open-gpu-device)
                        (only array-morphisms-gpu-plan register-gpu-device-backend!)))
         (let ((dev ((eval 'open-gpu-device) kind: (setting 'device))))
           ((eval 'register-gpu-device-backend!) dev)
           dev))))

;; The gradient monitor given to the trainer, or #f.
(define (trainer-monitor) (and (setting 'gradient-monitor) monitor))

(define shape
  (case (setting 'size)
    ((4) shape-4x4)
    ((6) shape-6x6)
    ((9) shape-9x9)
    (else (error "size must be 4, 6 or 9" (setting 'size)))))

;;; ==================================================================
;;; Data
;;; ==================================================================

(define (puzzle-key p) (sudoku-grid->tokens (sudoku-puzzle-grid p)))

;; The training set: the first train-size puzzles of train-csv when it
;; is given; otherwise puzzles generated down to min-givens or, with
;; train-givens a list of levels, an equal share generated down to each
;; level (a mix of easier and harder puzzles), each share with its own
;; seed.
(define (make-training-set)
  (let ((levels (setting 'train-givens))
        (bands (setting 'node-bands)))
    (cond
     ((and levels bands)
      (error "train-givens and node-bands cannot be combined"))
     ((setting 'train-csv)
      (read-sudoku-csv (setting 'train-csv) shape limit: (setting 'train-size)))
     (bands
      (generate-stratified-sudoku-dataset shape (setting 'train-size) bands
                                          seed: (setting 'train-seed)
                                          min-givens: (setting 'min-givens)))
     ((not levels)
      (generate-sudoku-dataset shape (setting 'train-size)
                               seed: (setting 'train-seed)
                               min-givens: (setting 'min-givens)))
     (else
      (let* ((k (length levels))
             (sizes (map (lambda (i) (+ (quotient (setting 'train-size) k)
                                        (if (< i (remainder (setting 'train-size) k)) 1 0)))
                         (iota k)))
             (parts (map (lambda (level size i)
                           (sudoku-dataset-puzzles
                            (generate-sudoku-dataset shape size
                                                     seed: (+ (setting 'train-seed) (* 1000 i))
                                                     min-givens: level)))
                         levels sizes (iota k))))
        (make-sudoku-dataset shape (apply append parts)
                             settings: `((train-givens . ,levels)
                                         (seed . ,(setting 'train-seed)))))))))

(define (make-datasets)
  ;; The training set, and a held-out set of the same shape whose puzzles
  ;; differ from every training puzzle.
  (let* ((train (make-training-set))
         (seen (make-hash-table equal?)))
    (for-each (lambda (p) (hash-table-set! seen (puzzle-key p) #t))
              (sudoku-dataset-puzzles train))
    (cond
     ((setting 'test-csv)
      ;; The first test-size puzzles of the file that are not training
      ;; puzzles; the file is read in growing prefixes until enough remain.
      (let loop ((limit (setting 'test-size)))
        (let* ((all (sudoku-dataset-puzzles
                     (read-sudoku-csv (setting 'test-csv) shape limit: limit)))
               (fresh (remove (lambda (p) (hash-table-exists? seen (puzzle-key p))) all)))
          (cond ((>= (length fresh) (setting 'test-size))
                 (values train
                         (make-sudoku-dataset shape (take fresh (setting 'test-size))
                                              settings: `((csv . ,(setting 'test-csv))
                                                          (held-out . #t)))))
                ((< (length all) limit)
                 (error "too few puzzles distinct from the training set" (setting 'test-csv)))
                (else (loop (* 2 limit)))))))
     ((setting 'node-bands)
        (let ((test (generate-stratified-sudoku-dataset
                     shape (setting 'test-size) (setting 'node-bands)
                     seed: (setting 'test-seed)
                     min-givens: (setting 'min-givens)
                     exclude: (lambda (p) (hash-table-exists? seen (puzzle-key p))))))
          (values train
                  (make-sudoku-dataset shape (sudoku-dataset-puzzles test)
                                       settings: (append (sudoku-dataset-settings test)
                                                         '((held-out . #t)))))))
     (else
        (let loop ((extra 0))
          (let* ((candidates (generate-sudoku-dataset shape (+ (setting 'test-size) extra)
                                                      seed: (setting 'test-seed)
                                                      min-givens: (setting 'min-givens)))
                 (fresh (remove (lambda (p) (hash-table-exists? seen (puzzle-key p)))
                                (sudoku-dataset-puzzles candidates))))
            (cond ((>= (length fresh) (setting 'test-size))
                   (values train
                           (make-sudoku-dataset shape (take fresh (setting 'test-size))
                                                settings: (append (sudoku-dataset-settings candidates)
                                                                  '((held-out . #t))))))
                  ((> extra (* 4 (setting 'test-size)))
                   (error "too few puzzles distinct from the training set"))
                  (else (loop (+ extra (setting 'test-size)))))))))))

(define (shuffled-indices n rng)
  (let ((v (list->vector (iota n))))
    (do ((i (- n 1) (- i 1))) ((< i 1) (vector->list v))
      (let* ((j (min i (inexact->exact (floor (* (+ i 1) (rng-uniform rng))))))
             (t (vector-ref v i)))
        (vector-set! v i (vector-ref v j))
        (vector-set! v j t)))))

;;; ==================================================================
;;; Logging
;;; ==================================================================

(define (append-line file . fields)
  ;; Appends one tab-separated record to FILE.  The files can be shown
  ;; as aligned columns with experiments/show-log.scm.
  (let ((port (open-output-file file #:append)))
    ((writer port delimiter: #\tab) (map ->string fields))
    (close-output-port port)))

(define (fmt x)
  (if (and (number? x) (inexact? x))
      (/ (round (* 10000 x)) 10000)
      x))

;;; ==================================================================
;;; Model and trainer
;;; ==================================================================

;; Records the gradients of every supervision step (default thresholds:
;; global norm above 10 or below 1e-7, or a ratio above 1000 between the
;; largest and smallest parameter norms).
(define monitor (make-gradient-monitor))

;; Registers the array-morphisms backends of the am backend, once.
(define am-backends-registered? #f)
(define (register-am-backends!)
  (unless am-backends-registered?
    (register-blas-backend! (make-blas-egg-backend))
    (register-activation-backend! (make-crunch-activation-backend))
    (register-crunch-codegen-backend!)
    (set! am-backends-registered? #t)))

;; On a device run, checks that training MODEL fits the device's memory
;; (see trm-device-memory-check) and prints the estimate.  It runs before
;; the residual-scale calibration and the first batch, so that a batch too
;; large is refused in seconds.
(define (check-device-memory! model)
  (when device
    (register-am-backends!)
    (let* ((e (trm-device-memory-check model device (setting 'batch)
                                       ema?: (and (setting 'ema) #t)
                                       halt-loss-weight: (setting 'halt-loss-weight)
                                       cross-entropy: (setting 'cross-entropy)
                                       lambda-consistency: (setting 'lambda-consistency)
                                       lambda-smoothness: (setting 'lambda-smoothness)))
           (gb (lambda (k) (device-bytes-text (alist-ref k e)))))
      (printf "Device memory for batches of ~A: step buffers ~A and training state ~A~A; all batch sizes ~A~%"
              (setting 'batch) (gb 'step) (gb 'state)
              (if (alist-ref 'total e)
                  (sprintf " of ~A (~A free)" (gb 'total) (gb 'free))
                  "")
              (gb 'all-sizes)))))

;; A model of the run's shape, uncalibrated, for check-device-memory!.
(define (shape-model)
  (make-trm (make-trm-config (sudoku-vocab-size shape) (sudoku-shape-cells shape)
                             hidden-dim: (setting 'hidden-dim)
                             n-layers: (setting 'n-layers)
                             n: (setting 'n) T: (setting 'T) n-sup: (setting 'n-sup)
                             network: (setting 'network)
                             multiple-of: (setting 'multiple-of)
                             residual-scale: (if (number? (setting 'residual-scale)) (setting 'residual-scale) 1.0)
                             dtype: (setting 'dtype))
            rng: (make-rng (setting 'model-seed))))

(define (make-new-trainer)
  (let* ((config (make-trm-config (sudoku-vocab-size shape) (sudoku-shape-cells shape)
                                  hidden-dim: (setting 'hidden-dim)
                                  n-layers: (setting 'n-layers)
                                  n: (setting 'n) T: (setting 'T) n-sup: (setting 'n-sup)
                                  network: (setting 'network)
                                  multiple-of: (setting 'multiple-of)
                                  residual-scale: (setting 'residual-scale)
                                  dtype: (setting 'dtype)))
         (model (make-trm config rng: (make-rng (setting 'model-seed))
                          calibration-target: (setting 'calibration-target)
                          calibration-step: (setting 'calibration-step))))
    (make-trm-trainer model
                      learning-rate: (setting 'learning-rate)
                      warmup-steps: (setting 'warmup)
                      total-steps: (setting 'total-steps)
                      weight-decay: (setting 'weight-decay)
                      ema-decay: (setting 'ema)
                      halt-loss-weight: (setting 'halt-loss-weight)
                      halt-exploration: (setting 'halt-exploration)
                      halt-exploration-rule: (setting 'halt-exploration-rule)
                      cross-entropy: (setting 'cross-entropy)
                      lambda-consistency: (setting 'lambda-consistency)
                      lambda-smoothness: (setting 'lambda-smoothness)
                      learning-rate-scales: (setting 'learning-rate-scales)
                      max-update-ratio: (setting 'max-update-ratio)
                      max-update-ratio-steps: (setting 'max-update-ratio-steps)
                      ce-loss-weight: (setting 'ce-loss-weight)
                      gradient-monitor: (trainer-monitor)
                      update-monitor: (and (setting 'health) update-forwarder)
                      rng: (make-rng (setting 'explore-seed))
                      backend: (setting 'backend)
                      device: device)))

;;; ==================================================================
;;; Run
;;; ==================================================================

;; Counts the batches in a row at the plateau of the cross-entropy.
(define plateau-watch
  (make-plateau-watch (log (exact->inexact (setting 'size)))
                      patience: (setting 'collapse-patience)
                      warn-after: (setting 'collapse-warning)))

;; The health monitor, made once the model exists (#f without health).
;; The trainer reports its updates to it through this forwarder, which
;; can be given to the trainer before the model is made or loaded.
(define health-monitor #f)

(define update-forwarder
  (object ((record-update! self step params)
           (when health-monitor (record-update! health-monitor step params)))))

(create-directory out-dir #t)

(define-values (train-set test-set)
  (if resuming?
      (values (read-sudoku-dataset (out-file "train.cbor"))
              (read-sudoku-dataset (out-file "test.cbor")))
      (let-values (((train test)
                    (if forking?
                        (values (read-sudoku-dataset (make-pathname from-dir "train.cbor"))
                                (read-sudoku-dataset (make-pathname from-dir "test.cbor")))
                        (make-datasets))))
        (with-output-to-file (out-file "settings.scm") (lambda () (write settings) (newline)))
        (write-sudoku-dataset (out-file "train.cbor") train)
        (write-sudoku-dataset (out-file "test.cbor") test)
        (append-line (out-file "log.tsv") "batch" "opt-step" "sup-steps" "loss" "ce"
                     "first-exact" "last-exact" "last-active" "lr" "seconds"
                     "grad-norm" "grad-max" "grad-inf" "grad-issues")
        (append-line (out-file "eval.tsv") "batch" "set" "cell-accuracy" "exact-accuracy"
                     "halted-exact-accuracy" "mean-halt-step" "step-exact-accuracy")
        (values train test))))

(define train-puzzles (list->vector (sudoku-dataset-puzzles train-set)))
(define test-puzzles (sudoku-dataset-puzzles test-set))

(define-values (trainer start-batch data-rng order)
  (if (or resuming? forking?)
      (let-values (((trainer extra)
                    (load-trm-checkpoint
                     (if forking? from (out-file "checkpoint.cbor"))
                     gradient-monitor: (trainer-monitor)
                     update-monitor: (and (setting 'health) update-forwarder)
                     device: device
                     ;; A total-steps given again replaces the saved decay length.
                     overrides: (append
                                 (match (assq 'total-steps arguments)
                                   (#f '())
                                   (('total-steps . 'auto)
                                    `((total-steps . ,(* (setting 'batches) (setting 'n-sup)))))
                                   (('total-steps . steps) `((total-steps . ,steps))))
                                 ;; A backend given again switches the run's backend.
                                 (match (assq 'backend arguments)
                                   (#f '())
                                   (('backend . backend) `((backend . ,backend))))
                                 ;; A fork's changes to the trainer.
                                 (if forking?
                                     (filter-map (lambda (p)
                                                   (let ((name (alist-ref (car p) fork-settings)))
                                                     (and name (cons name (cdr p)))))
                                                 arguments)
                                     '())))))
        (values trainer
                (alist-ref 'batch extra)
                (rng-from-state (alist-ref 'rng-state extra))
                (alist-ref 'order extra)))
      (begin
        (check-device-memory! (shape-model))
        (values (make-new-trainer) 0 (make-rng (setting 'data-seed)) '()))))

(define model (trainer-model trainer))

;; The backend of the trainer: the setting of a new run, or on resuming
;; the one saved in the checkpoint unless backend is given again.
(define backend (alist-ref 'backend (trainer-settings trainer)))

(when (eq? backend 'am) (register-am-backends!))

(when (or resuming? forking?) (check-device-memory! model))

(printf "~A ~A: ~A training and ~A held-out ~Ax~A puzzles, ~A parameters~%"
        (cond (resuming? "Resuming") (forking? "Forking") (else "Starting")) out-dir
        (vector-length train-puzzles) (length test-puzzles)
        (sudoku-shape-size shape) (sudoku-shape-size shape)
        (trm-parameter-count (trm-config model)))
(printf "  residual scale ~A~A~%" (trm-config-residual-scale (trm-config model))
        (if (eq? (setting 'residual-scale) 'auto)
            (sprintf " (calibrated: recursion gain after step ~A at most ~A)"
                     (let ((step (setting 'calibration-step)))
                       (if (eq? step 'last) (setting 'n-sup) step))
                     (setting 'calibration-target))
            ""))
(printf "  backend ~A~A~%" backend (if device (sprintf ", device ~A" (setting 'device)) ""))
(when (or resuming? forking?)
  (printf "  from ~Abatch ~A, learning-rate decay ending at optimizer step ~A~%"
          (if forking? (sprintf "~A, " from) "") start-batch
          (alist-ref 'total-steps (trainer-settings trainer))))
(when forking?
  (for-each (lambda (p)
              (when (assq (car p) fork-settings)
                (printf "  ~A ~S~%" (car p) (cdr p))))
            arguments))

(define (next-batch order)
  ;; The indices of the next batch and the rest of the epoch's order.
  (let* ((order (if (null? order)
                    (shuffled-indices (vector-length train-puzzles) data-rng)
                    order))
         (n (min (setting 'batch) (length order))))
    (values (take order n) (drop order n))))

(define (batch-examples indices)
  (map (lambda (i)
         (let ((p (vector-ref train-puzzles i)))
           (sudoku-puzzle->trm-example
            (if (setting 'augment)
                (sudoku-transform-puzzle (random-sudoku-transform shape data-rng) p)
                p))))
       indices))

(define (evaluate! batch)
  ;; Evaluates on the held-out set and on part of the training set;
  ;; returns the exact accuracies as (test . train).
  (let ((vars (trainer-eval-vars trainer))
        (train-part (take (vector->list train-puzzles)
                          (min (setting 'eval-train) (vector-length train-puzzles)))))
    (map (lambda (name puzzles)
           (let ((r (sudoku-evaluate model puzzles vars: vars
                                     halt-threshold: (setting 'halt-threshold)
                                     backend: backend
                                     arrays: (and device (trainer-eval-arrays trainer)))))
             (append-line (out-file "eval.tsv") batch name
                          (fmt (alist-ref 'cell-accuracy r))
                          (fmt (alist-ref 'exact-accuracy r))
                          (fmt (alist-ref 'halted-exact-accuracy r))
                          (fmt (alist-ref 'mean-halt-step r))
                          (map fmt (alist-ref 'step-exact-accuracy r)))
             (printf "  eval ~A batch ~A: cell ~A exact ~A halted-exact ~A mean halt ~A~%"
                     name batch (fmt (alist-ref 'cell-accuracy r))
                     (fmt (alist-ref 'exact-accuracy r))
                     (fmt (alist-ref 'halted-exact-accuracy r))
                     (fmt (alist-ref 'mean-halt-step r)))
             (flush-output)
             (cons name (alist-ref 'exact-accuracy r))))
         '(test train)
         (list test-puzzles train-part))))

(define parameter-names
  (map (lambda (entry) (path->string (car entry)))
       (tree-paths (vars-params (trm-vars model)))))

(define (gradient-stats-of record)
  (alist-ref 'stats (alist-ref 'gradient-health record)))

;; Whether the records carry the gradient monitor's health checks.
(define (monitored? records)
  (and (pair? records) (alist-ref 'gradient-health (car records)) #t))

(define (batch-issues records)
  ;; The distinct issues of the health checks of RECORDS, as text; - with
  ;; none or without the gradient monitor.
  (let ((issues (if (monitored? records)
                    (delete-duplicates
                     (append-map (lambda (r) (alist-ref 'issues (alist-ref 'gradient-health r)))
                                 records))
                    '())))
    (if (null? issues) "-" (string-intersperse (map symbol->string issues) ","))))

(define (append-row file header . fields)
  ;; Appends FIELDS to FILE, writing the HEADER line first for a new file.
  (unless (file-exists? file) (apply append-line file header))
  (apply append-line file fields))

(define gain-puzzles
  (map (lambda (p) (sudoku-grid->tokens (sudoku-puzzle-grid p)))
       (take (vector->list train-puzzles) (min 16 (vector-length train-puzzles)))))

(define (record-gain! batch)
  (let ((gains (trm-recursion-gain model gain-puzzles vars: (trainer-eval-vars trainer))))
    (append-row (out-file "gain.tsv") '("batch" "gain-per-step") batch (map fmt gains))
    (printf "  recursion gain batch ~A: ~A~%" batch (map (lambda (g) (fmt (/ (round (* 10 g)) 10))) gains))))

(define (record-gradients! batch records)
  ;; The per-parameter gradient norms of each supervision step of the
  ;; batch, and a summary of the monitor's recent history; nothing
  ;; without the gradient monitor.
  (when (monitored? records) (record-gradients-monitored! batch records)))

(define (record-gradients-monitored! batch records)
  (for-each (lambda (r)
              (for-each (lambda (ls)
                          (append-row (out-file "grads.tsv")
                                      '("batch" "sup-step" "parameter" "l2-norm" "inf-norm" "mean-abs")
                                      batch (alist-ref 'supervision-step r)
                                      (list-ref parameter-names (alist-ref 'layer ls))
                                      (alist-ref 'l2-norm ls) (alist-ref 'inf-norm ls)
                                      (alist-ref 'mean-abs ls)))
                        (alist-ref 'layer-stats (gradient-stats-of r))))
            records)
  (let ((d (diagnose-training monitor)))
    (printf "  gradients batch ~A: last ~A steps mean ~A max ~A min ~A, unhealthy ~A, warnings ~A~%"
            batch (alist-ref 'recent-steps d)
            (fmt (alist-ref 'mean-gradient-norm d)) (fmt (alist-ref 'max-gradient-norm d))
            (fmt (alist-ref 'min-gradient-norm d)) (alist-ref 'unhealthy-steps d)
            (alist-ref 'warning-count d))))

(define (record-states! batch records)
  ;; The state statistics of each supervision step of the batch.
  (for-each (lambda (r)
              (apply append-row (out-file "states.tsv")
                     '("batch" "step" "active" "y-rms" "z-rms" "y-spread" "z-spread"
                       "y-change" "z-change")
                     batch (alist-ref 'supervision-step r) (alist-ref 'active r)
                     (map (lambda (k) (alist-ref k r))
                          '(y-rms z-rms y-spread z-spread y-change z-change))))
            records))

(define (diagnose! batch records)
  (record-gradients! batch records)
  (record-states! batch records)
  (record-gain! batch))

(define (save! batch order #!optional (name "checkpoint.cbor"))
  (save-trm-checkpoint (out-file "checkpoint.tmp") trainer
                       extra: `((batch . ,batch)
                                (rng-state . ,(rng-state data-rng))
                                (order . ,order)))
  (rename-file (out-file "checkpoint.tmp") (out-file name) #t))

(define (keep-checkpoint! batch order)
  ;; checkpoint-B.cbor for the batches listed in checkpoint-keep.
  (when (and (setting 'checkpoint-keep) (memv batch (setting 'checkpoint-keep)))
    (save! batch order (sprintf "checkpoint-~A.cbor" batch))))

(define probe-puzzles
  (map (lambda (p) (sudoku-grid->tokens (sudoku-puzzle-grid p)))
       (take (vector->list train-puzzles) (min (setting 'probe-size) (vector-length train-puzzles)))))

(when (setting 'health)
  (set! health-monitor
    (make-trm-health-monitor model probe-puzzles
                             backend: backend
                             until: (setting 'health-until)
                             every: (setting 'diagnose-every)
                             sublayer-every: (setting 'sublayer-every)
                             plateau: (log (exact->inexact (setting 'size))))))

(define (field-text x)
  (cond ((not x) "-")
        ((number? x) (fmt x))
        ((list? x) (map field-text x))
        (else x)))

(define (record-health! batch records)
  ;; Probes the model when the batch is due and writes early.tsv,
  ;; updates.tsv and sublayers.tsv.
  (when health-monitor
    (let* ((start (current-process-milliseconds))
           (row (health-record! health-monitor batch records)))
      (when row
        (let* ((get (lambda (k) (alist-ref k row)))
               (ends (lambda (k) (let ((xs (get k))) (list (first xs) (last xs)))))
               (seconds (/ (- (current-process-milliseconds) start) 1000.0)))
          (apply append-row (out-file "early.tsv")
                 '("batch" "opt-step" "ce" "y-spread" "ratio-min" "ratio-median" "ratio-max"
                   "ratio-max-parameter" "y-rank-first" "y-rank-last" "z-rank-first" "z-rank-last"
                   "gain-first" "gain-last" "cycle-z-first" "cycle-x-first" "cycle-ratio-first"
                   "cycle-z-last" "cycle-x-last" "cycle-ratio-last" "embedding-rank" "status"
                   "reasons" "y-rank" "z-rank" "gain" "probe-seconds")
                 (map field-text
                      (append (list batch (trainer-step trainer) (get 'ce) (get 'y-spread)
                                    (get 'ratio-min) (get 'ratio-median) (get 'ratio-max)
                                    (get 'ratio-max-parameter))
                              (ends 'y-rank) (ends 'z-rank) (ends 'gain)
                              (get 'cycle-first) (get 'cycle-last)
                              (list (get 'embedding-rank) (get 'status)
                                    (if (null? (get 'reasons))
                                        "-"
                                        (string-intersperse (get 'reasons) "; "))
                                    (get 'y-rank) (get 'z-rank) (get 'gain) seconds))))
          (for-each (lambda (u)
                      (append-row (out-file "updates.tsv") '("batch" "parameter" "mean" "max")
                                  batch (car u) (field-text (cadr u)) (field-text (caddr u))))
                    (get 'updates))
          (for-each (lambda (s)
                      (append-row (out-file "sublayers.tsv") '("batch" "part" "spread")
                                  batch (car s) (field-text (cdr s))))
                    (or (get 'sublayers) '()))
          (unless (eq? (get 'status) 'healthy)
            (printf "  health batch ~A: ~A (~A)~%" batch (get 'status)
                    (string-intersperse (get 'reasons) "; "))
            (flush-output)))))))

(define start-time (current-seconds))

(define (stop-collapsed! batch)
  ;; Reports a collapsed run in collapsed.txt and on the output, and
  ;; exits with status 2.
  (let ((text (sprintf "Collapsed at batch ~A: the mean cross-entropy has been at the plateau ln ~A = ~A for ~A batches, since batch ~A.~%The checkpoint of batch ~A is saved.  Collapse is less likely with a lower learning-rate, a longer warmup or a bound on the early updates (max-update-ratio, max-update-ratio-steps).~%"
                       batch (setting 'size) (fmt (log (exact->inexact (setting 'size))))
                       (plateau-streak plateau-watch) (plateau-since plateau-watch) batch)))
    (with-output-to-file (out-file "collapsed.txt") (lambda () (display text)))
    (display text)
    (flush-output)
    (exit 2)))

(unless resuming?
  (record-gain! start-batch)
  (record-health! start-batch '())
  (keep-checkpoint! start-batch order))

(let loop ((b start-batch) (order order))
  (cond
   ((>= b (setting 'batches))
    (save! b order)
    ;; The last batch was evaluated already when it fell on eval-every.
    (unless (and (> b start-batch) (zero? (modulo b (setting 'eval-every))))
      (evaluate! b))
    (printf "Done after ~A batches.~%" b))
   (else
    (let-values (((indices order) (next-batch order)))
      (let* ((records (trm-train-batch! trainer (batch-examples indices)))
             (field (lambda (r k) (alist-ref k r)))
             (b (+ b 1)))
        (for-each (lambda (r)
                    (append-row (out-file "steps.tsv")
                                '("batch" "step" "active" "solved" "halted" "halted-solved"
                                  "halt-loss" "consistency" "smoothness")
                                b (field r 'supervision-step) (field r 'active)
                                (fmt (field r 'exact-accuracy)) (field r 'halted)
                                (field r 'halted-solved) (fmt (field r 'halt-loss))
                                (fmt (field r 'consistency)) (fmt (field r 'smoothness))))
                  records)
        (append-line (out-file "log.tsv") b (trainer-step trainer) (length records)
                     (fmt (mean (map (lambda (r) (field r 'loss)) records)))
                     (fmt (mean (map (lambda (r) (field r 'ce)) records)))
                     (fmt (field (first records) 'exact-accuracy))
                     (fmt (field (last records) 'exact-accuracy))
                     (field (last records) 'active)
                     (field (last records) 'learning-rate)
                     (- (current-seconds) start-time)
                     (fmt (mean (map (lambda (r) (field r 'grad-norm)) records)))
                     (fmt (apply max (map (lambda (r) (field r 'grad-norm)) records)))
                     (if (monitored? records)
                         (fmt (apply max (map (lambda (r) (alist-ref 'global-inf-norm
                                                                     (gradient-stats-of r)))
                                              records)))
                         "-")
                     (batch-issues records))
        (record-health! b records)
        (let ((status (plateau-observe! plateau-watch b
                                        (mean (map (lambda (r) (field r 'ce)) records)))))
          (when (and (eq? status 'warning)
                     (= (plateau-streak plateau-watch) (setting 'collapse-warning)))
            (printf "  warning, batch ~A: the cross-entropy has been at the plateau ln ~A since batch ~A~%"
                    b (setting 'size) (plateau-since plateau-watch))
            (flush-output))
          (when (eq? status 'collapsed)
            (save! b order)
            (stop-collapsed! b)))
        (when (zero? (modulo b 10))
          (printf "batch ~A: ~A step(s), loss ~A, exact ~A -> ~A, ~A s~%"
                  b (length records)
                  (fmt (field (first records) 'loss)) (fmt (field (first records) 'exact-accuracy))
                  (fmt (field (last records) 'exact-accuracy)) (- (current-seconds) start-time))
          (flush-output))
        (when (zero? (modulo b (setting 'checkpoint-every)))
          (save! b order))
        (keep-checkpoint! b order)
        (when (and (setting 'diagnose-every)
                   (zero? (modulo b (setting 'diagnose-every)))
                   (not (zero? (modulo b (setting 'eval-every)))))
          (diagnose! b records))
        (let ((reached?
               (and (zero? (modulo b (setting 'eval-every)))
                    (let ((acc (begin (diagnose! b records)
                                      (evaluate! b))))
                      (and (setting 'target)
                           (>= (alist-ref (setting 'target-set) acc) (setting 'target)))))))
          (if reached?
              (begin
                (save! b order)
                (printf "Target exact accuracy ~A on the ~A set reached after ~A batches.~%"
                        (setting 'target) (setting 'target-set) b))
              (loop b order))))))))

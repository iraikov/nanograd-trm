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
;;; chunks of 64 puzzles and the remainder.  The consistency and
;;; smoothness losses need backend=strict.  Given again on resuming, it
;;; switches the backend of the run from there on; the checkpoint keeps
;;; the choice.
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
        nanograd-trm
        nanograd-trm-train
        nanograd-trm-sudoku
        nanograd-trm-analysis
        (only array-morphisms-blas-exec register-blas-backend!)
        (only array-morphisms-blas-egg-backend make-blas-egg-backend)
        (only array-morphisms-activation-exec register-activation-backend!)
        (only array-morphisms-crunch-activations make-crunch-activation-backend)
        (only array-morphisms-crunch-codegen register-crunch-codegen-backend!))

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
    (explore-seed . 4)
    (lambda-consistency . 0.0)  ; weight of the consistency loss on the z history
    (lambda-smoothness . 0.0)   ; weight of the smoothness loss on the z history
    (backend . strict)          ; strict, or am: compiled supervision steps and evaluation
    (eval-every . 100)
    (eval-train . 256)          ; training puzzles evaluated (unaugmented)
    (checkpoint-every . 100)
    (diagnose-every . #f)       ; gradients, states and gain also every this many batches
    (target . #f)
    (target-set . test)
    (halt-threshold . 0.5)))    ; evaluation: halt at halting probability above this

(define (parse-arguments args)
  (map (lambda (arg)
         (let ((i (substring-index "=" arg)))
           (unless i (error "arguments are key=value" arg))
           (let ((key (string->symbol (substring arg 0 i)))
                 (value (substring arg (+ i 1))))
             (cons key (if (memq key '(out train-csv test-csv))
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

;; Settings that may change when a run is resumed.
(define resumable-settings
  '(batches total-steps eval-every checkpoint-every diagnose-every target target-set
    halt-threshold backend))

(define settings
  (let ((given (alist-delete 'out arguments)))
    (for-each (lambda (p)
                (unless (assq (car p) default-settings)
                  (error "unknown setting" (car p)))
                (when (and resuming? (not (memq (car p) resumable-settings)))
                  (error "only these settings can change on resuming" resumable-settings)))
              given)
    (let ((base (if resuming?
                    (with-input-from-file (out-file "settings.scm") read)
                    default-settings)))
      ;; Settings added after a run started take their default values.
      (let ((merged (map (lambda (p) (or (assq (car p) given) p))
                         (append base (remove (lambda (p) (assq (car p) base))
                                              default-settings)))))
        ;; A new run fixes the length of its decay; a resumed run keeps
        ;; the one in its checkpoint.
        (if (and (not resuming?) (eq? (alist-ref 'total-steps merged) 'auto))
            (alist-update 'total-steps
                          (* (alist-ref 'batches merged) (alist-ref 'n-sup merged))
                          merged)
            merged)))))

(define (setting key) (alist-ref key settings))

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
                      lambda-consistency: (setting 'lambda-consistency)
                      lambda-smoothness: (setting 'lambda-smoothness)
                      gradient-monitor: monitor
                      rng: (make-rng (setting 'explore-seed))
                      backend: (setting 'backend))))

;;; ==================================================================
;;; Run
;;; ==================================================================

(create-directory out-dir #t)

(define-values (train-set test-set)
  (if resuming?
      (values (read-sudoku-dataset (out-file "train.cbor"))
              (read-sudoku-dataset (out-file "test.cbor")))
      (let-values (((train test) (make-datasets)))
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
  (if resuming?
      (let-values (((trainer extra)
                    (load-trm-checkpoint
                     (out-file "checkpoint.cbor")
                     gradient-monitor: monitor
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
                                   (('backend . backend) `((backend . ,backend))))))))
        (values trainer
                (alist-ref 'batch extra)
                (rng-from-state (alist-ref 'rng-state extra))
                (alist-ref 'order extra)))
      (values (make-new-trainer) 0 (make-rng (setting 'data-seed)) '())))

(define model (trainer-model trainer))

;; The backend of the trainer: the setting of a new run, or on resuming
;; the one saved in the checkpoint unless backend is given again.
(define backend (alist-ref 'backend (trainer-settings trainer)))

(when (eq? backend 'am)
  (register-blas-backend! (make-blas-egg-backend))
  (register-activation-backend! (make-crunch-activation-backend))
  (register-crunch-codegen-backend!))

(printf "~A ~A: ~A training and ~A held-out ~Ax~A puzzles, ~A parameters~%"
        (if resuming? "Resuming" "Starting") out-dir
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
(printf "  backend ~A~%" backend)
(when resuming?
  (printf "  from batch ~A, learning-rate decay ending at optimizer step ~A~%" start-batch
          (alist-ref 'total-steps (trainer-settings trainer))))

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
                                     backend: backend)))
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

(define (batch-issues records)
  ;; The distinct issues of the health checks of RECORDS, as text.
  (let ((issues (delete-duplicates
                 (append-map (lambda (r) (alist-ref 'issues (alist-ref 'gradient-health r)))
                             records))))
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
  ;; batch, and a summary of the monitor's recent history.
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

(define (save! batch order)
  (save-trm-checkpoint (out-file "checkpoint.tmp") trainer
                       extra: `((batch . ,batch)
                                (rng-state . ,(rng-state data-rng))
                                (order . ,order)))
  (rename-file (out-file "checkpoint.tmp") (out-file "checkpoint.cbor") #t))

(define start-time (current-seconds))

(unless resuming? (record-gain! 0))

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
                     (fmt (apply max (map (lambda (r) (alist-ref 'global-inf-norm
                                                                 (gradient-stats-of r)))
                                          records)))
                     (batch-issues records))
        (when (zero? (modulo b 10))
          (printf "batch ~A: ~A step(s), loss ~A, exact ~A -> ~A, ~A s~%"
                  b (length records)
                  (fmt (field (first records) 'loss)) (fmt (field (first records) 'exact-accuracy))
                  (fmt (field (last records) 'exact-accuracy)) (- (current-seconds) start-time))
          (flush-output))
        (when (zero? (modulo b (setting 'checkpoint-every)))
          (save! b order))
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

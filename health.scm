;;;; health.scm - early-training health of the Tiny Recursive Model
;;;
;;; A TRM can collapse early in training: the recursion comes to map
;;; every problem to the same answer, the cross-entropy settles at the
;;; uniform distribution over the answer classes, and the gradient that
;;; could restore the dependence on the input vanishes with it.  This
;;; module measures the quantities that describe that state and the
;;; dynamics leading to it, on a fixed probe set of problems that stays
;;; the same for a whole run:
;;;
;;;   update ratios     ||W_after - W_before|| / ||W_before|| of every
;;;                     parameter around each optimizer step
;;;   effective rank    of the answer state y and the latent state z
;;;                     across the probe problems, after each supervision
;;;                     step: the exponential of the entropy of the
;;;                     normalized singular values of the centered states
;;;                     (1: one direction of variation; 0: none)
;;;   probe gain        the relative change of y after each supervision
;;;                     step for a small random change of the embedded
;;;                     input, divided by the size of that change
;;;   cycle sensitivity the relative change of z after one latent
;;;                     recursion for a small change of z, and for a
;;;                     small change of x, and the ratio of the second to
;;;                     the first: a recursion that contracts z faster
;;;                     than x renews it forgets the input
;;;   sublayer spread   the spread across problems of the output of each
;;;                     sublayer of the network (MLP-Mixer networks)
;;;   embedding rank    the effective rank of the embedding table
;;;
;;; The spread of a set of states is the root mean square of their
;;; deviations from the mean over problems, relative to the root mean
;;; square of their entries; 0 means that the states do not depend on the
;;; problem.
;;;
;;; The probe runs either on strict tensors or, with backend am, through
;;; compiled functions of the model (made on first use, one
;;; specialization for the probe's size).  Both run on whichever
;;; variables they are given, normally the model's live variables.
;;;
;;; A health monitor (make-trm-health-monitor) collects these per batch.
;;; It is also an update monitor for make-trm-trainer, so that the
;;; trainer reports every optimizer step to it.
;;;
;;; A plateau watch (make-plateau-watch) needs no probe: it counts the
;;; consecutive batches whose cross-entropy lies at the plateau of the
;;; uniform distribution.  Runs that learn slowly can stay there for
;;; more than a hundred batches and still leave it, and the spread of
;;; the states can come near 0 on the way, so the watch only calls a run
;;; collapsed after a long stay.

(module nanograd-trm-health
  (
   ;; Linear algebra
   symmetric-eigenvalues effective-rank state-rank relative-spread

   ;; Update ratios
   make-update-tracker update-tracker? update-tracker-take!

   ;; Probe
   probe-trajectory probe-gain cycle-sensitivities sublayer-spreads
   embedding-rank

   ;; Monitor
   make-trm-health-monitor trm-health-monitor?
   health-due? health-record! health-status health-history health-thresholds
   default-health-thresholds health-status-of

   ;; Plateau watch
   make-plateau-watch plateau-watch? plateau-observe! plateau-streak plateau-since
   )

  (import
   scheme
   (chicken base)
   (chicken format)
   (chicken sort)
   (srfi 1)
   (srfi 4)
   yasos
   (only blas dgemm RowMajor NoTrans Trans)
   nanograd-autograd
   nanograd-spec
   (only nanograd-mlp-mixer make-token-mixing-spec make-channel-mixing-spec)
   (only nanograd-blocks make-norm-spec)
   (only nanograd-array-morphisms make-am-function am-function-call)
   (only nanograd-gradient-detach detach)
   nanograd-trm
   (only nanograd-trm-train record-update!)
   )

  ;;; ==================================================================
  ;;; Vectors
  ;;; ==================================================================

  (define (square x) (* x x))

  (define (vref v i) (if (f32vector? v) (f32vector-ref v i) (f64vector-ref v i)))
  (define (vlength v) (if (f32vector? v) (f32vector-length v) (f64vector-length v)))

  (define (vector-copy-of v)
    ;; A fresh f64vector with the entries of the number vector V.
    (let* ((n (vlength v)) (out (make-f64vector n)))
      (do ((i 0 (+ i 1))) ((= i n) out)
        (f64vector-set! out i (vref v i)))))

  (define (norm-of v)
    (let ((n (vlength v)))
      (let loop ((i 0) (s 0.0))
        (if (= i n) (sqrt s) (loop (+ i 1) (+ s (* (vref v i) (vref v i))))))))

  (define (difference-norm a b)
    ;; ||a - b|| for number vectors of equal length.
    (let ((n (vlength a)))
      (let loop ((i 0) (s 0.0))
        (if (= i n)
            (sqrt s)
            (let ((d (- (vref a i) (vref b i)))) (loop (+ i 1) (+ s (* d d))))))))

  (define (tensor-norm t) (norm-of (tensor-data t)))

  (define (median xs)
    (let* ((s (sort xs <)) (n (length s)))
      (cond ((zero? n) #f)
            ((odd? n) (list-ref s (quotient n 2)))
            (else (/ (+ (list-ref s (- (quotient n 2) 1)) (list-ref s (quotient n 2))) 2.0)))))

  ;;; ==================================================================
  ;;; Linear algebra
  ;;; ==================================================================

  (define (symmetric-eigenvalues a n)
    "The eigenvalues of the symmetric N x N matrix A (an f64vector in
     row-major order, not changed), in decreasing order, by the cyclic
     Jacobi method."
    (let ((m (vector-copy-of a))
          (at (lambda (m i j) (f64vector-ref m (+ (* i n) j)))))
      (define (set m i j x) (f64vector-set! m (+ (* i n) j) x))
      (define (off-diagonal)
        (let loop ((i 0) (s 0.0))
          (if (= i n)
              s
              (loop (+ i 1)
                    (let inner ((j 0) (s s))
                      (if (= j n) s (inner (+ j 1) (if (= i j) s (+ s (square (at m i j)))))))))))
      (define (total)
        (let loop ((i 0) (s 0.0))
          (if (= i (* n n)) s (loop (+ i 1) (+ s (square (f64vector-ref m i)))))))
      (define (rotate! p q)
        ;; Zeroes m[p][q] by a rotation in the (p, q) plane.
        (let ((apq (at m p q)))
          (unless (zero? apq)
            (let* ((app (at m p p)) (aqq (at m q q))
                   (theta (/ (- aqq app) (* 2.0 apq)))
                   (t (/ (if (negative? theta) -1.0 1.0)
                         (+ (abs theta) (sqrt (+ (* theta theta) 1.0)))))
                   (c (/ 1.0 (sqrt (+ (* t t) 1.0))))
                   (s (* t c)))
              (do ((k 0 (+ k 1))) ((= k n))
                (let ((akp (at m k p)) (akq (at m k q)))
                  (set m k p (- (* c akp) (* s akq)))
                  (set m k q (+ (* s akp) (* c akq)))))
              (do ((k 0 (+ k 1))) ((= k n))
                (let ((apk (at m p k)) (aqk (at m q k)))
                  (set m p k (- (* c apk) (* s aqk)))
                  (set m q k (+ (* s apk) (* c aqk)))))))))
      (let ((scale (total)))
        (let sweep ((k 0))
          (when (and (< k 100) (> (off-diagonal) (* 1e-24 (max scale 1e-300))))
            (do ((p 0 (+ p 1))) ((= p n))
              (do ((q (+ p 1) (+ q 1))) ((= q n))
                (rotate! p q)))
            (sweep (+ k 1)))))
      (sort (list-tabulate n (lambda (i) (at m i i))) >)))

  (define (gram rows k data #!key (center? #t))
    ;; The ROWS x ROWS matrix A A^T of the ROWS x K matrix A in DATA (a
    ;; number vector, row-major), with A's rows centered on their mean row
    ;; when CENTER?.
    (let ((a (make-f64vector (* rows k) 0.0)))
      (do ((j 0 (+ j 1))) ((= j k))
        (let ((mean (if center?
                        (let loop ((i 0) (s 0.0))
                          (if (= i rows) (/ s rows) (loop (+ i 1) (+ s (vref data (+ (* i k) j))))))
                        0.0)))
          (do ((i 0 (+ i 1))) ((= i rows))
            (f64vector-set! a (+ (* i k) j) (- (vref data (+ (* i k) j)) mean)))))
      (dgemm RowMajor NoTrans Trans rows rows k 1.0 a a 0.0 (make-f64vector (* rows rows) 0.0))))

  (define (effective-rank data rows k #!key (center? #t))
    "The effective rank of the ROWS x K matrix in DATA (a number vector,
     row-major), with its rows centered on their mean when CENTER?: the
     exponential of the entropy of its singular values divided by their
     sum.  It lies between 1 (one direction) and the number of rows, and
     is 0 for a matrix of zeros."
    (let* ((sigmas (map (lambda (l) (sqrt (max l 0.0)))
                        (symmetric-eigenvalues (gram rows k data center?: center?) rows)))
           (total (apply + sigmas)))
      (if (<= total 0.0)
          0.0
          (exp (- (fold (lambda (s h) (if (> s 0.0)
                                           (let ((p (/ s total))) (+ h (* p (log p))))
                                           h))
                        0.0 sigmas))))))

  (define (state-rank t)
    "The effective rank across problems of the batch tensor T (B, ...):
     each problem's entries form one row, centered on the mean row."
    (let ((shape (tensor-shape t)))
      (effective-rank (tensor-data t) (car shape) (apply * (cdr shape)))))

  (define (relative-spread t)
    "The root mean square of the deviations of the rows of the batch
     tensor T (B, ...) from their mean row, divided by the root mean
     square of the entries of T (0 when T is 0)."
    (let* ((shape (tensor-shape t))
           (rows (car shape))
           (k (apply * (cdr shape)))
           (v (tensor-data t)))
      (let loop ((j 0) (dev 0.0) (all 0.0))
        (if (= j k)
            (if (zero? all) 0.0 (sqrt (/ dev all)))
            (let ((mean (let m ((i 0) (s 0.0))
                          (if (= i rows) (/ s rows) (m (+ i 1) (+ s (vref v (+ (* i k) j))))))))
              (let inner ((i 0) (dev dev) (all all))
                (if (= i rows)
                    (loop (+ j 1) dev all)
                    (let ((x (vref v (+ (* i k) j))))
                      (inner (+ i 1) (+ dev (square (- x mean))) (+ all (* x x)))))))))))

  ;;; ==================================================================
  ;;; Update ratios
  ;;; ==================================================================

  (define-predicate update-tracker?)
  (define-operation (update-tracker-take! tracker))

  (define (make-update-tracker params names)
    "An update monitor (see make-trm-trainer) for the parameter tensors
     PARAMS, named NAMES (strings).  It keeps a copy of every parameter;
     each record-update! compares the parameters with that copy, adds the
     ratio ||W - W_before|| / max(||W_before||, ||W||) of each parameter
     to its running sum and maximum, and takes a new copy.

       (update-tracker-take! tracker)
           the ratios since the last take: a list over parameters of
           (name mean max), with mean and max over the updates seen, or
           '() when there was none; the sums are reset"
    (let ((copies (map (lambda (p) (vector-copy-of (tensor-data p))) params))
          (sums (map (lambda (p) 0.0) params))
          (maxima (map (lambda (p) 0.0) params))
          (count 0))
      (object
       ((update-tracker? self) #t)
       ((record-update! self step ps)
        (let ((ratios (map (lambda (p old)
                             (let* ((v (tensor-data p))
                                    (d (difference-norm v old))
                                    (base (max (norm-of old) (norm-of v))))
                               (if (zero? base) 0.0 (/ d base))))
                           ps copies)))
          (set! sums (map + sums ratios))
          (set! maxima (map max maxima ratios))
          (set! copies (map (lambda (p) (vector-copy-of (tensor-data p))) ps))
          (set! count (+ count 1))))
       ((update-tracker-take! self)
        (let ((result (if (zero? count)
                          '()
                          (map (lambda (name s m) (list name (/ s count) m)) names sums maxima))))
          (set! sums (map (lambda (s) 0.0) sums))
          (set! maxima (map (lambda (m) 0.0) maxima))
          (set! count 0)
          result)))))

  ;;; ==================================================================
  ;;; Probe
  ;;; ==================================================================

  (define (arg args name) (cdr (assq name args)))

  ;; Compiled probe functions, made on first use, by model.
  (define recursion-functions '())
  (define cycle-functions '())

  (define (probe-recursion-function model)
    ;; One deep recursion from an embedded input: (vars x y z) -> (y z).
    (cond ((assq model recursion-functions) => cdr)
          (else
           (let ((f (make-am-function
                     (lambda (args)
                       (let-values (((y z logits q)
                                     (trm-deep-recursion model (arg args 'x) (arg args 'y)
                                                         (arg args 'z) vars: (arg args 'vars))))
                         `((y . ,y) (z . ,z))))
                     name: 'trm-probe-recursion)))
             (set! recursion-functions (cons (cons model f) recursion-functions))
             f))))

  (define (probe-cycle-function model)
    ;; One latent recursion: (vars x y z) -> (y z).
    (cond ((assq model cycle-functions) => cdr)
          (else
           (let ((f (make-am-function
                     (lambda (args)
                       (let-values (((y z) (trm-latent-recursion model (arg args 'x) (arg args 'y)
                                                                 (arg args 'z) vars: (arg args 'vars))))
                         `((y . ,y) (z . ,z))))
                     name: 'trm-probe-cycle)))
             (set! cycle-functions (cons (cons model f) cycle-functions))
             f))))

  (define (run-compiled f vars x y z)
    (let-values (((outs grads) (am-function-call f `((vars . ,vars) (x . ,x) (y . ,y) (z . ,z))
                                                 copy?: #t)))
      (values (arg outs 'y) (arg outs 'z))))

  (define (deep-step model vars x y z backend)
    ;; The next y and z of one supervision step without gradients.
    (case backend
      ((am) (run-compiled (probe-recursion-function model) vars x y z))
      (else (let-values (((y z logits q) (trm-deep-recursion model x y z vars: vars)))
              (values y z)))))

  (define (cycle-step model vars x y z backend)
    (case backend
      ((am) (run-compiled (probe-cycle-function model) vars x y z))
      (else (let-values (((y z) (trm-latent-recursion model x y z vars: vars)))
              (values (detach y) (detach z))))))

  (define (frozen vars) (vars-map detach vars))

  (define (probe-input model vars tokens)
    (detach (trm-embed model tokens vars: vars)))

  (define (perturbed t eps seed)
    ;; T plus a normal random tensor (from a generator seeded with SEED)
    ;; scaled to EPS times the norm of T.
    (let* ((rng (make-rng seed))
           (noise (make-sampled-tensor (tensor-shape t) (tensor-dtype t)
                                       (lambda () (rng-normal rng)) requires-grad?: #f))
           (size (tensor-norm t)))
      (if (zero? size)
          (add t (scale-op noise (/ eps (tensor-norm noise))))
          (add t (scale-op noise (/ (* eps size) (tensor-norm noise)))))))

  (define (relative-change a b)
    ;; ||a - b|| / ||a||, 0 when a is 0.
    (let ((size (tensor-norm a)))
      (if (zero? size) 0.0 (/ (difference-norm (tensor-data a) (tensor-data b)) size))))

  (define (trajectory model vars x tokens backend n-sup)
    ;; The states before step 1 and after each of N-SUP supervision
    ;; steps: a list of (y . z), N-SUP + 1 long.
    (let-values (((y0 z0) (trm-initial-state model vars: vars batch-size: (length tokens))))
      (let loop ((s 1) (y y0) (z z0) (acc (list (cons y0 z0))))
        (if (> s n-sup)
            (reverse acc)
            (let-values (((y z) (deep-step model vars x y z backend)))
              (loop (+ s 1) y z (cons (cons y z) acc)))))))

  (define (probe-trajectory model tokens #!key (vars #f) (backend 'strict) (n-sup #f))
    "The states of MODEL on the problems TOKENS (a list of token-id
     lists) with the variables VARS (default the model's own), without
     gradients: a list of N-SUP + 1 pairs (y . z), the initial states and
     the states after each supervision step.  BACKEND is strict or am."
    (let* ((vars (frozen (or vars (trm-vars model))))
           (n-sup (or n-sup (trm-config-n-sup (trm-config model)))))
      (trajectory model vars (probe-input model vars tokens) tokens backend n-sup)))

  (define (probe-gain model tokens #!key (vars #f) (backend 'strict) (n-sup #f)
                      (eps 1e-4) (seed 0) (states #f))
    "As trm-recursion-gain (the same perturbation of the embedded input
     for the same SEED), computed with BACKEND.  STATES, when given, is the
     trajectory of the unperturbed input from probe-trajectory with the
     same arguments, which saves running it again."
    (let* ((vars (frozen (or vars (trm-vars model))))
           (n-sup (or n-sup (trm-config-n-sup (trm-config model))))
           (x (probe-input model vars tokens))
           (base (or states (trajectory model vars x tokens backend n-sup)))
           (moved (trajectory model vars (perturbed x eps seed) tokens backend n-sup)))
      (map (lambda (a b) (/ (relative-change (car a) (car b)) eps))
           (cdr base) (cdr moved))))

  (define (cycle-sensitivities model tokens y z #!key (vars #f) (backend 'strict)
                               (eps 1e-4) (seed 1))
    "The sensitivities of one latent recursion of MODEL from the states Y
     and Z on the problems TOKENS: three values, the relative change of
     the new z for a change of relative size EPS of z, divided by EPS;
     the same for a change of the embedded input x; and the second
     divided by the first (#f when the first is 0)."
    (let* ((vars (frozen (or vars (trm-vars model))))
           (x (probe-input model vars tokens)))
      (let*-values (((y1 z1) (cycle-step model vars x y z backend))
                    ((y2 z2) (cycle-step model vars x y (perturbed z eps seed) backend))
                    ((y3 z3) (cycle-step model vars (perturbed x eps (+ seed 1)) y z backend)))
        (let ((sz (/ (relative-change z1 z2) eps))
              (sx (/ (relative-change z1 z3) eps)))
          (values sz sx (and (> sz 0.0) (/ sx sz)))))))

  (define (sublayer-spreads model tokens y z #!key (vars #f))
    "For an MLP-Mixer MODEL, the spread across the problems TOKENS of the
     output of each part of the network in the first network application
     of a latent recursion from the states Y and Z, on strict tensors: an
     association list from names (x, input, blockI/token-mix,
     blockI/norm1, blockI/channel-mix, blockI/out) to spreads.  #f for
     other networks."
    (let ((config (trm-config model)))
      (and (eq? (trm-config-network config) 'mixer)
           (let* ((vars (frozen (or vars (trm-vars model))))
                  (L (trm-config-seq-len config))
                  (D (trm-config-hidden-dim config))
                  (dtype (trm-config-dtype config))
                  (token-mix (make-token-mixing-spec L kind: 'swiglu
                                                     hidden-dim: (trm-token-hidden-dim config)
                                                     use-bias: #f init: 'lecun-normal
                                                     dtype: dtype name: 'token-mix))
                  (channel-mix (make-channel-mixing-spec D kind: 'swiglu
                                                         mlp-hidden-dim: (trm-channel-hidden-dim config)
                                                         use-bias: #f init: 'lecun-normal
                                                         dtype: dtype name: 'channel-mix))
                  (norm (make-norm-spec 'rmsnorm D learnable-weight: #f eps: 1e-5
                                        dtype: dtype name: 'norm))
                  (net-vars (child-vars vars 'net))
                  (apply-spec (lambda (spec vs input)
                                (let-values (((out state) (layer-apply spec vs input))) out)))
                  (x (probe-input model vars tokens))
                  (input (add z (add y x))))
             (let loop ((i 0) (h input)
                        (acc `((input . ,(relative-spread input)) (x . ,(relative-spread x)))))
               (if (= i (trm-config-n-layers config))
                   (reverse acc)
                   (let* ((name (string-append "block" (number->string i)))
                          (block (child-vars net-vars (string->symbol name)))
                          (t (apply-spec token-mix (child-vars block 'token-mix) h))
                          (h1 (apply-spec norm (child-vars block 'norm1) (add h t)))
                          (c (apply-spec channel-mix (child-vars block 'channel-mix) h1))
                          (out (apply-spec norm (child-vars block 'norm2) (add h1 c)))
                          (key (lambda (part) (string->symbol (string-append name "/" part)))))
                     (loop (+ i 1) out
                           (append (list (cons (key "out") (relative-spread out))
                                         (cons (key "channel-mix") (relative-spread c))
                                         (cons (key "norm1") (relative-spread h1))
                                         (cons (key "token-mix") (relative-spread t)))
                                   acc)))))))))

  (define (embedding-rank model #!key (vars #f))
    "The effective rank of MODEL's embedding table (V, D), uncentered."
    (let* ((table (tree-ref (vars-params (or vars (trm-vars model))) '(embedding table)))
           (shape (tensor-shape table)))
      (effective-rank (tensor-data table) (car shape) (cadr shape) center?: #f)))

  ;;; ==================================================================
  ;;; Status
  ;;; ==================================================================

  (define default-health-thresholds
    ;; collapse-margin   CE down to this below the plateau counts as on it
    ;; collapse-ceiling  CE up to this above the plateau counts as on it
    ;; collapse-spread   training y-spread below this, on the plateau:
    ;;                   collapsed
    ;; warning-spread    y-spread below this: warning
    ;; warning-rank      probe y rank after the last step below this:
    ;;                   warning
    ;; warning-gain      probe gain after the last step below this:
    ;;                   warning
    '((collapse-margin . 0.02)
      (collapse-ceiling . 0.05)
      (collapse-spread . 0.05)
      (warning-spread . 0.2)
      (warning-rank . 1.5)
      (warning-gain . 0.05)))

  (define (threshold thresholds name)
    (cond ((assq name thresholds) => cdr)
          (else (cdr (assq name default-health-thresholds)))))

  (define (health-status-of row plateau thresholds)
    "The status of a health record ROW (an association list with ce,
     y-spread, y-rank and gain, any of which may be missing or #f): a
     pair (status . reasons), status healthy, warning or collapsed and
     reasons a list of strings.  PLATEAU is the cross-entropy of the
     uniform distribution over the answer classes."
    (let* ((get (lambda (k) (cond ((assq k row) => cdr) (else #f))))
           (ce (get 'ce))
           (spread (get 'y-spread))
           (rank (let ((r (get 'y-rank))) (and (pair? r) (last r))))
           (gain (let ((g (get 'gain))) (and (pair? g) (last g))))
           (on-plateau (and ce plateau
                            (<= (- plateau (threshold thresholds 'collapse-margin))
                                ce
                                (+ plateau (threshold thresholds 'collapse-ceiling)))))
           (reasons
            (filter-map
             (lambda (x) x)
             (list (and on-plateau (sprintf "ce ~A at the plateau ~A" ce plateau))
                   (and spread (< spread (threshold thresholds 'warning-spread))
                        (sprintf "y-spread ~A" spread))
                   (and rank (< rank (threshold thresholds 'warning-rank))
                        (sprintf "y rank ~A" rank))
                   (and gain (< gain (threshold thresholds 'warning-gain))
                        (sprintf "gain ~A" gain))))))
      (cons (cond ((and on-plateau spread (< spread (threshold thresholds 'collapse-spread)))
                   'collapsed)
                  ((pair? reasons) 'warning)
                  (else 'healthy))
            reasons)))

  ;;; ==================================================================
  ;;; Monitor
  ;;; ==================================================================

  (define-predicate trm-health-monitor?)
  (define-operation (health-due? monitor batch))
  (define-operation (health-record! monitor . arguments))
  (define-operation (health-status monitor))
  (define-operation (health-history monitor))
  (define-operation (health-thresholds monitor))

  (define (mean-of xs) (if (null? xs) #f (/ (apply + xs) (length xs))))

  (define (make-trm-health-monitor model probe-tokens
                                   #!key
                                   (backend 'strict)
                                   (until 100)
                                   (every #f)
                                   (sublayer-every 5)
                                   (sublayer-problems 16)
                                   (plateau #f)
                                   (thresholds '())
                                   (eps 1e-4)
                                   (seed 0))
    "A health monitor of the TRM MODEL on the fixed problems
     PROBE-TOKENS (a list of token-id lists), probed with BACKEND (strict
     or am).

     A batch b is due when b <= UNTIL or, with EVERY, when b is a multiple
     of EVERY.  The sublayer spreads are measured on the first
     SUBLAYER-PROBLEMS problems at due batches that are multiples of
     SUBLAYER-EVERY (#f: never).  PLATEAU is the cross-entropy of the
     uniform distribution over the answer classes (default log(V - 1),
     for answers that never use one token of the vocabulary, as the
     blank of a Sudoku).  THRESHOLDS overrides entries of
     default-health-thresholds.  EPS and SEED set the perturbations.

     The monitor is an update monitor: given to make-trm-trainer as
     update-monitor:, it tracks the update ratio of every parameter.

     Operations:
       (health-due? monitor b)
       (health-record! monitor b records [vars: VARS])
           when b is due, probes the model with VARS (default its live
           variables) and returns a record, an association list:
             batch, opt-step (the updates seen so far), ce (mean over
             RECORDS, the trainer's step records of batch b; #f without),
             y-spread (of the last step record), updates (a list of
             (name mean max) update ratios since the last record),
             ratio-min, ratio-median, ratio-max, ratio-max-parameter
             (over the mean ratios), y-rank and z-rank (lists over the
             supervision steps), gain (list over the steps), cycle-first
             and cycle-last (lists (z-sensitivity x-sensitivity ratio)
             from the initial states and from the states before the last
             step), embedding-rank, sublayers (an association list, or
             #f), status and reasons;
           otherwise returns #f.  Records are kept in the history.
       (health-status monitor)    (status . reasons) of the last record
       (health-history monitor)   the records, oldest first
       (health-thresholds monitor)"
    (let* ((config (trm-config model))
           (n-sup (trm-config-n-sup config))
           (plateau (or plateau (log (- (trm-config-vocab-size config) 1))))
           (paths (tree-paths (vars-params (trm-vars model))))
           (tracker (make-update-tracker (map cdr paths)
                                         (map (lambda (e) (path->string (car e))) paths)))
           (thresholds (append thresholds default-health-thresholds))
           (updates 0)
           (history '())
           (status '(healthy)))
      (define (due? b)
        (or (<= b until) (and every (zero? (modulo b every)))))
      (define (record b records vars)
        (let* ((vars (or vars (trm-vars model)))
               (states (probe-trajectory model probe-tokens vars: vars backend: backend))
               (gain (probe-gain model probe-tokens vars: vars backend: backend eps: eps
                                 seed: seed states: states))
               (cycle (lambda (pair)
                        (let-values (((sz sx ratio)
                                      (cycle-sensitivities model probe-tokens (car pair) (cdr pair)
                                                           vars: vars backend: backend
                                                           eps: eps seed: (+ seed 1))))
                          (list sz sx ratio))))
               (ratios (update-tracker-take! tracker))
               (means (map cadr ratios))
               (largest (and (pair? ratios)
                             (fold (lambda (r best) (if (> (cadr r) (cadr best)) r best))
                                   (car ratios) (cdr ratios))))
               (sublayers
                (and sublayer-every (zero? (modulo b sublayer-every))
                     (let ((k (min sublayer-problems (length probe-tokens)))
                           (first-k (lambda (t) (select-rows t (min sublayer-problems
                                                                     (length probe-tokens))))))
                       (sublayer-spreads model (take probe-tokens k)
                                         (first-k (car (car states))) (first-k (cdr (car states)))
                                         vars: vars))))
               (row `((batch . ,b)
                      (opt-step . ,updates)
                      (ce . ,(mean-of (filter-map (lambda (r) (cond ((assq 'ce r) => cdr) (else #f)))
                                                  records)))
                      (y-spread . ,(and (pair? records)
                                        (cond ((assq 'y-spread (last records)) => cdr) (else #f))))
                      (updates . ,ratios)
                      (ratio-min . ,(and (pair? means) (apply min means)))
                      (ratio-median . ,(median means))
                      (ratio-max . ,(and largest (cadr largest)))
                      (ratio-max-parameter . ,(and largest (car largest)))
                      (y-rank . ,(map (lambda (p) (state-rank (car p))) (cdr states)))
                      (z-rank . ,(map (lambda (p) (state-rank (cdr p))) (cdr states)))
                      (gain . ,gain)
                      (cycle-first . ,(cycle (car states)))
                      (cycle-last . ,(cycle (list-ref states (- n-sup 1))))
                      (embedding-rank . ,(embedding-rank model vars: vars))
                      (sublayers . ,sublayers)))
               (s (health-status-of row plateau thresholds))
               (row (append row `((status . ,(car s)) (reasons . ,(cdr s))))))
          (set! status s)
          (set! history (cons row history))
          row))
      (object
       ((trm-health-monitor? self) #t)
       ((record-update! self step params)
        (set! updates (+ updates 1))
        (record-update! tracker step params))
       ((health-due? self b) (due? b))
       ((health-record! self b records #!key (vars #f))
        (and (due? b) (record b records vars)))
       ((health-status self) status)
       ((health-history self) (reverse history))
       ((health-thresholds self) thresholds))))

  (define (select-rows t k)
    ;; The first K rows of the batch tensor T, as a fresh tensor.
    (let* ((shape (tensor-shape t))
           (size (apply * (cdr shape)))
           (src (tensor-data t))
           (dtype (tensor-dtype t))
           (out (case dtype ((f32) (make-f32vector (* k size))) ((f64) (make-f64vector (* k size))))))
      (do ((i 0 (+ i 1))) ((= i (* k size)))
        (case dtype
          ((f32) (f32vector-set! out i (f32vector-ref src i)))
          ((f64) (f64vector-set! out i (f64vector-ref src i)))))
      (make-base-tensor out (cons k (cdr shape)) dtype #f)))

;;; ==================================================================
  ;;; Plateau watch
  ;;; ==================================================================

  (define-predicate plateau-watch?)
  (define-operation (plateau-observe! watch batch ce))
  (define-operation (plateau-streak watch))
  (define-operation (plateau-since watch))

  (define (make-plateau-watch plateau #!key (patience 250) (warn-after 25)
                              (margin 0.02) (ceiling 0.05))
    "A watch over the cross-entropy of a run, whose plateau (the
     cross-entropy of the uniform distribution over the answer classes)
     is PLATEAU.  A batch is at the plateau when its cross-entropy lies
     between PLATEAU - MARGIN and PLATEAU + CEILING.

     Operations:
       (plateau-observe! watch b ce)
           records the mean cross-entropy CE of batch b and returns the
           status: collapsed when the last PATIENCE batches (#f: never)
           were all at the plateau, warning when at least the last
           WARN-AFTER were, healthy otherwise
       (plateau-streak watch)  the number of consecutive batches at the
                               plateau, up to the last one observed
       (plateau-since watch)   the first batch of that stretch, or #f"
    (let ((streak 0)
          (since #f))
      (object
       ((plateau-watch? self) #t)
       ((plateau-observe! self b ce)
        (if (<= (- plateau margin) ce (+ plateau ceiling))
            (begin
              (when (zero? streak) (set! since b))
              (set! streak (+ streak 1)))
            (begin
              (set! streak 0)
              (set! since #f)))
        (cond ((and patience (>= streak patience)) 'collapsed)
              ((>= streak warn-after) 'warning)
              (else 'healthy)))
       ((plateau-streak self) streak)
       ((plateau-since self) since))))

) ;; end module

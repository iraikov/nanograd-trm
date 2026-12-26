;;;; trm-train.scm - training and evaluation of the Tiny Recursive Model
;;;
;;; Training a TRM (see nanograd-trm) uses deep supervision: each batch
;;; of problems is refined over up to N_sup supervision steps, and every
;;; step is a complete training step of its own.
;;;
;;;   y, z = y_init, z_init
;;;   for s = 1 .. N_sup, while some problem of the batch is active:
;;;     x = embed(tokens of the active problems)
;;;     (y, z), logits, q = deep_recursion(x, y, z)
;;;     loss = CE(logits, targets) + BCE(q, problem solved)
;;;     backward; clip; optimizer step; EMA update; zero gradients
;;;     drop the problems whose halting logit q is positive
;;;
;;; The states y and z come out of the deep recursion cut from the
;;; graph, so each step learns only from its own last latent recursion.
;;; The halting target of a problem is 1 when the predicted answer
;;; (the most likely token at every position) is correct at every
;;; position that counts, and 0 otherwise; the halting head thus learns
;;; to recognize a solved problem.  A problem whose halting logit becomes
;;; positive takes no further part in the batch.
;;;
;;; The cross-entropy of a problem is the mean over its counted
;;; positions; an optional mask per problem gives the weight of each
;;; position (0 leaves it out, for example for positions whose answer
;;; is already given in the input).  The batch loss is the mean over the active problems.  Two
;;; optional self-supervised terms act on the latent states of the
;;; last recursion: consistency (adjacent states should be close) and
;;; smoothness (small second differences), each with its own weight.
;;;
;;; The optimizer is AdamW with the reference settings (beta2 0.95,
;;; weight decay 1.0), with a learning-rate schedule, clipping by the
;;; global gradient norm and an exponential moving average (EMA) of the
;;; parameters.  Evaluation normally uses the EMA parameters and runs
;;; all N_sup steps, recording the step at which each problem would have
;;; halted.
;;;
;;; A checkpoint holds everything needed to continue training exactly:
;;; the configuration, the variables, the EMA parameters, the optimizer
;;; moments and step count, and the trainer's settings and step count.
;;;
;;; A trainer on a device keeps the parameters, the optimizer moments,
;;; the EMA parameters and the states y and z of a batch on that device
;;; for the whole run, and runs the clipping, the optimizer step and the
;;; EMA update there as one compiled update function.  Each supervision
;;; step reads back only the halting logits, the halting targets and the
;;; scalars of the step's record.

(module nanograd-trm-train
  (
   ;; Examples
   trm-example trm-example? make-trm-example
   trm-example-tokens trm-example-targets trm-example-mask

   ;; Trainer
   make-trm-trainer trm-trainer?
   trainer-model trainer-optimizer trainer-ema trainer-step
   trainer-settings trainer-eval-vars trainer-rng
   trainer-device trainer-eval-arrays trainer-sync!
   trm-train-batch!
   record-update!
   trm-device-memory-check

   ;; Evaluation
   trm-evaluate halt-logit-threshold

   ;; Checkpoints
   save-trm-checkpoint load-trm-checkpoint
   )

  (import
   scheme
   (chicken base)
   (chicken format)
   (chicken keyword)
   (srfi 1)
   (srfi 4)
   yasos
   datatype
   (only cbor write-cbor-file)
   nanograd-autograd
   nanograd-spec
   (only nanograd-optimizer make-adamw step! set-learning-rate! get-learning-rate
         optimizer->serializable restore-optimizer!)
   (only nanograd-training make-constant-schedule make-linear-warmup-schedule
         make-cosine-schedule clip-gradients-by-norm! compute-gradient-norm)
   (only nanograd-ema make-ema ema-update! ema-get-params)
   (only nanograd-self-supervised-losses consistency-loss smoothness-loss)
   (only nanograd-gradient-detach detach)
   (only nanograd-diagnostics record-step!)
   nanograd-trm
   (only nanograd-trm-am make-trm-train-function trm-am-train-step
         trm-am-eval-function trm-am-deep-recursion trm-am-train-bindings
         trm-am-bucket-size trm-am-device-evaluation)
   (only nanograd-array-morphisms am-function-place am-function-call/async am-binding-leaves
         morphism->srfi4 am-function-memory)
   (only nanograd-device-train make-device-train-state device-train-update! device-train-arrays
         device-train-ema-arrays device-train-sync! make-device-row-gather
         device-train-place device-train-step/async!)
   (only array-morphisms-core make-morphism)
   (only array-morphisms-device-array device? device-put device-copy device-get
         device-array-free! device-array? device-array-device future-value
         device-memory-info device-out-of-memory-error device-bytes-text device-label)
   (only (chicken string) string-intersperse)
   )

  ;;; ==================================================================
  ;;; Examples
  ;;; ==================================================================

  (define (id-list? x) (and (list? x) (every integer? x)))
  (define (mask? x) (or (not x) (and (list? x) (every real? x))))

  ;; One training or test problem: its input token ids, the target token
  ;; id at each position, and optionally the weight of each position in
  ;; the loss and in the accuracy (#f counts every position).
  (define-datatype trm-example trm-example?
    (TRMExample (tokens id-list?)
                (targets id-list?)
                (mask mask?)))

  (define (make-trm-example tokens targets #!key (mask #f))
    "A problem with input TOKENS and answer TARGETS, lists of token ids of
     equal length.  MASK, when given, is a list of non-negative weights,
     one per position: positions of weight 0 are neither trained on nor
     scored."
    (unless (= (length tokens) (length targets))
      (error 'make-trm-example "tokens and targets differ in length"
             (length tokens) (length targets)))
    (when (and mask (not (= (length mask) (length tokens))))
      (error 'make-trm-example "mask and tokens differ in length"
             (length mask) (length tokens)))
    (TRMExample tokens targets mask))

  (define (trm-example-tokens e)
    (cases trm-example e (TRMExample (tokens targets mask) tokens)))
  (define (trm-example-targets e)
    (cases trm-example e (TRMExample (tokens targets mask) targets)))
  (define (trm-example-mask e)
    (cases trm-example e (TRMExample (tokens targets mask) mask)))

  ;;; ==================================================================
  ;;; Tensor helpers
  ;;; ==================================================================

  (define (list->dtype-vector dtype xs)
    (let ((xs (map exact->inexact xs)))
      (case dtype
        ((f32) (list->f32vector xs))
        ((f64) (list->f64vector xs)))))

  (define (dtype-vector->list dtype v)
    (case dtype
      ((f32) (f32vector->list v))
      ((f64) (f64vector->list v))))

  (define (constant dtype xs shape)
    "A tensor of SHAPE holding the numbers XS, without gradients."
    (make-base-tensor (list->dtype-vector dtype xs) shape dtype #f))

  (define (scalar-value t)
    (car (dtype-vector->list (tensor-dtype t) (tensor-data t))))

  (define (tensor-array t)
    ;; The host array over the data of the tensor T, sharing its vector.
    (make-morphism (tensor-data t) (tensor-shape t) (tensor-dtype t)))

  (define (select-examples t indices)
    "The examples INDICES (a list of positions along the first axis) of
     T, copied into a new tensor without gradients."
    (let* ((dtype (tensor-dtype t))
           (shape (tensor-shape t))
           (size (apply * (cdr shape)))
           (src (tensor-data t))
           (out (case dtype
                  ((f32) (make-f32vector (* (length indices) size)))
                  ((f64) (make-f64vector (* (length indices) size))))))
      (let loop ((indices indices) (i 0))
        (unless (null? indices)
          (let ((from (* (car indices) size))
                (to (* i size)))
            (do ((j 0 (+ j 1))) ((= j size))
              (case dtype
                ((f32) (f32vector-set! out (+ to j) (f32vector-ref src (+ from j))))
                ((f64) (f64vector-set! out (+ to j) (f64vector-ref src (+ from j)))))))
          (loop (cdr indices) (+ i 1))))
      (make-base-tensor out (cons (length indices) (cdr shape)) dtype #f)))

  (define (state-statistics t previous)
    "Three root mean squares of the state T, a tensor whose first axis
     runs over B problems: of its entries; of their deviations from the
     mean over the problems, which is 0 when the state does not depend
     on the problem; and of its change from PREVIOUS, a state of the same
     shape.  Returned as three values."
    (let* ((shape (tensor-shape t))
           (B (car shape))
           (m (apply * (cdr shape)))
           (n (* B m))
           (ref (lambda (u)
                  (let ((v (tensor-data u)))
                    (case (tensor-dtype u)
                      ((f32) (lambda (i) (f32vector-ref v i)))
                      ((f64) (lambda (i) (f64vector-ref v i)))))))
           (x (ref t))
           (p (ref previous))
           (means (make-f64vector m 0.0)))
      (do ((i 0 (+ i 1))) ((= i n))
        (let ((j (modulo i m)))
          (f64vector-set! means j (+ (f64vector-ref means j) (/ (x i) B)))))
      (let loop ((i 0) (squares 0.0) (deviations 0.0) (changes 0.0))
        (if (= i n)
            (let ((root (lambda (sum) (if (zero? n) 0.0 (sqrt (/ sum n))))))
              (values (root squares) (root deviations) (root changes)))
            (let ((xi (x i)))
              (loop (+ i 1)
                    (+ squares (* xi xi))
                    (let ((d (- xi (f64vector-ref means (modulo i m))))) (+ deviations (* d d)))
                    (let ((c (- xi (p i)))) (+ changes (* c c)))))))))

  (define (predictions logits)
    "The most likely token at every position of LOGITS (B, L, V), as a
     list of B lists of L token ids.  Ties go to the smaller id."
    (let* ((shape (tensor-shape logits))
           (B (car shape))
           (L (cadr shape))
           (V (caddr shape))
           (data (tensor-data logits))
           (ref (case (tensor-dtype logits)
                  ((f32) f32vector-ref)
                  ((f64) f64vector-ref))))
      (list-tabulate
       B
       (lambda (b)
         (list-tabulate
          L
          (lambda (l)
            (let ((off (* (+ (* b L) l) V)))
              (let loop ((v 1) (best 0) (best-value (ref data off)))
                (cond ((= v V) best)
                      ((> (ref data (+ off v)) best-value)
                       (loop (+ v 1) v (ref data (+ off v))))
                      (else (loop (+ v 1) best best-value)))))))))))

  (define (confidences logits)
    "The probability of the most likely token at every position of LOGITS
     (B, L, V) under the softmax over the V tokens, as a list of B lists
     of L numbers.  It lies between 1/V and 1."
    (let* ((shape (tensor-shape logits))
           (B (car shape))
           (L (cadr shape))
           (V (caddr shape))
           (data (tensor-data logits))
           (ref (case (tensor-dtype logits)
                  ((f32) f32vector-ref)
                  ((f64) f64vector-ref))))
      (list-tabulate
       B
       (lambda (b)
         (list-tabulate
          L
          (lambda (l)
            (let* ((off (* (+ (* b L) l) V))
                   (best (let loop ((v 1) (best (ref data off)))
                           (if (= v V) best (loop (+ v 1) (max best (ref data (+ off v))))))))
              ;; softmax of the largest logit: 1 / sum_v exp(l_v - l_max)
              (let loop ((v 0) (sum 0.0))
                (if (= v V)
                    (/ 1.0 sum)
                    (loop (+ v 1) (+ sum (exp (- (ref data (+ off v)) best)))))))))))))

  (define (position-weights example)
    (or (trm-example-mask example)
        (make-list (length (trm-example-tokens example)) 1)))

  ;; Scores one problem: the number of counted positions, the number of
  ;; them predicted correctly, and whether all of them are correct.
  (define (score example predicted)
    (let loop ((p predicted) (t (trm-example-targets example))
               (w (position-weights example)) (counted 0) (correct 0))
      (if (null? p)
          (values counted correct (= counted correct))
          (if (> (car w) 0)
              (loop (cdr p) (cdr t) (cdr w) (+ counted 1)
                    (if (= (car p) (car t)) (+ correct 1) correct))
              (loop (cdr p) (cdr t) (cdr w) counted correct)))))

  (define (ratio a b) (if (zero? b) 0.0 (exact->inexact (/ a b))))

  (define (batch-score examples predicted)
    "Scores the problems EXAMPLES against their PREDICTED tokens: three
     values, the counted positions, those predicted correctly, and per
     problem 1 if all its counted positions are correct, else 0."
    (let loop ((es examples) (ps predicted) (counted 0) (correct 0) (solved '()))
      (if (pair? es)
          (let-values (((c k all?) (score (car es) (car ps))))
            (loop (cdr es) (cdr ps) (+ counted c) (+ correct k) (cons (if all? 1 0) solved)))
          (values counted correct (reverse solved)))))

  ;;; ==================================================================
  ;;; Trainer
  ;;; ==================================================================

  (define-predicate trm-trainer?)
  (define-operation (trainer-model trainer))
  (define-operation (trainer-optimizer trainer))
  (define-operation (trainer-ema trainer))
  (define-operation (trainer-step trainer))
  (define-operation (trainer-settings trainer))
  (define-operation (trainer-rng trainer))
  (define-operation (trainer-eval-vars trainer))
  (define-operation (trainer-device trainer))
  (define-operation (trainer-eval-arrays trainer))
  (define-operation (trainer-sync! trainer))
  (define-operation (trm-train-batch! trainer examples))

  (define (default-schedule learning-rate min-learning-rate warmup-steps total-steps)
    (cond (total-steps
           (make-cosine-schedule learning-rate min-learning-rate total-steps
                                 warmup-steps: warmup-steps))
          ((> warmup-steps 0)
           (make-linear-warmup-schedule 0.0 learning-rate warmup-steps))
          (else (make-constant-schedule learning-rate))))

  ;; The operation an update monitor provides: called after every
  ;; optimizer step with the trainer's step count (after the step) and
  ;; the parameter tensors, in the order of (parameters model).
  (define-operation (record-update! monitor step parameters))

  ;; Number vectors of either float type.
  (define (vref v i) (if (f32vector? v) (f32vector-ref v i) (f64vector-ref v i)))
  (define (vset! v i x) (if (f32vector? v) (f32vector-set! v i x) (f64vector-set! v i x)))
  (define (vlength v) (if (f32vector? v) (f32vector-length v) (f64vector-length v)))
  (define (data-copy v)
    (let* ((n (vlength v)) (out (if (f32vector? v) (make-f32vector n) (make-f64vector n))))
      (do ((i 0 (+ i 1))) ((= i n) out)
        (vset! out i (vref v i)))))

  (define (update-factors model params scales)
    ;; The factor of each parameter in PARAMS: that of the first entry
    ;; of SCALES whose prefix starts the parameter's path, else 1.
    (let ((paths (tree-paths (vars-params (trm-vars model)))))
      (map (lambda (p)
             (let* ((entry (find (lambda (e) (eq? (cdr e) p)) paths))
                    (name (if entry (path->string (car entry)) ""))
                    (hit (find (lambda (s)
                                   (let ((prefix (car s)))
                                     (and (<= (string-length prefix) (string-length name))
                                          (string=? prefix
                                                    (substring name 0 (string-length prefix))))))
                                 scales)))
               (if hit (exact->inexact (cadr hit)) 1.0)))
           params)))

  (define (adjust-updates! params before factors max-ratio)
    ;; Scales the update W - W_before of each parameter by its factor,
    ;; then, with MAX-RATIO, down to at most MAX-RATIO ||W_before||.
    (for-each
     (lambda (p b f)
       (let ((v (tensor-data p)))
         (unless (= f 1)
           (do ((i 0 (+ i 1))) ((= i (vlength v)))
             (vset! v i (+ (vref b i) (* f (- (vref v i) (vref b i)))))))
         (when max-ratio
           (let loop ((i 0) (d 0.0) (n 0.0))
             (if (< i (vlength v))
                 (let ((x (- (vref v i) (vref b i))))
                   (loop (+ i 1) (+ d (* x x)) (+ n (* (vref b i) (vref b i)))))
                 (let ((d (sqrt d)) (n (sqrt n)))
                   (when (and (> n 0) (> d (* max-ratio n)))
                     (let ((c (/ (* max-ratio n) d)))
                       (do ((i 0 (+ i 1))) ((= i (vlength v)))
                         (vset! v i (+ (vref b i) (* c (- (vref v i) (vref b i))))))))))))))
     params before factors))

  ;;; ==================================================================
  ;;; Device memory
  ;;; ==================================================================

  ;; The size in bytes of one element of dtype.
  (define (dtype-bytes dtype)
    (case dtype ((f64 s64 u64) 8) ((f32 s32 u32) 4) (else 8)))

  ;; The bytes of the tensor t.
  (define (tensor-bytes t)
    (* (apply * (tensor-shape t)) (dtype-bytes (tensor-dtype t))))

  ;; The largest batch, rounded down to a multiple of 8 when at least 8,
  ;; whose bytes, fixed plus per-row times the batch, stay within room.
  (define (batch-within room fixed per-row)
    (let ((b (if (> per-row 0) (inexact->exact (floor (/ (- room fixed) per-row))) 0)))
      (cond ((< b 1) 0) ((< b 8) b) (else (* 8 (quotient b 8))))))

  (define (trm-device-memory-check model device batch-size
                                   #!key (ema? #t) (halt-loss-weight 1.0) (cross-entropy 'softmax)
                                   (lambda-consistency 0.0) (lambda-smoothness 0.0))
    "Estimates the device memory that training MODEL on DEVICE with
     batches of BATCH-SIZE problems needs, and checks it against the
     memory DEVICE has free, before any long work such as a calibration
     or the first batch.  A dry trace of the supervision step for the full
     batch measures its buffers; it takes seconds and commits no memory.
     The training state adds the parameters, the two AdamW moments, the
     EMA (with EMA?) and the states y and z.  The keyword arguments
     HALT-LOSS-WEIGHT to LAMBDA-SMOOTHNESS are the trainer's (see
     make-trm-trainer).

     When the step and the state do not fit the free memory less a margin
     for the driver (the larger of 64 MiB and a fiftieth of the device),
     it signals device-out-of-memory (array-morphisms-device-array) with
     the largest batch that fits.  A batch whose problems halt runs at
     smaller batch sizes as well (powers of two), and each size keeps its
     own buffers; when all of them together do not fit, it warns and
     names the largest batch for which they do.  On a device that does
     not report its memory, such as the host device, it only estimates.

     Returns an association list: step (bytes of the step's buffers),
     buffers (their count), largest (bytes of the largest), state (bytes
     of the training state), needed (step plus state), all-sizes (the
     bytes of all the batch sizes' buffers and the state), and, when the
     device reports its memory, total, free and margin."
    (let* ((config (trm-config model))
           (B batch-size)
           (L (trm-config-seq-len config))
           (f (make-trm-train-function model halt-loss-weight: halt-loss-weight
                                       cross-entropy: cross-entropy
                                       lambda-consistency: lambda-consistency
                                       lambda-smoothness: lambda-smoothness
                                       donate: '((y . y) (z . z))
                                       statistics?: #t))
           (problems (list-tabulate B (lambda (b) (make-list L 0))))
           (weights (list-tabulate B (lambda (b) (make-list L 1)))))
      (let*-values (((y0 z0) (trm-initial-state model batch-size: B)))
        (let* ((memory (am-function-memory f (trm-am-train-bindings model problems y0 z0 problems weights)))
               (step (cdr (assq 'bytes memory)))
               (params (apply + (map (lambda (l) (tensor-bytes (cdr l)))
                                     (am-binding-leaves (cons 'vars (trm-vars model))))))
               (fixed (* params (if ema? 4 3)))
               (states (+ (tensor-bytes y0) (tensor-bytes z0)))
               (per-row (/ (+ step states) B))
               (state (+ fixed states))
               (needed (+ step state))
               ;; The batch sizes a batch shrinks to: B and the powers of
               ;; two below it.
               (sizes (cons B (let loop ((b 1) (l '())) (if (< b B) (loop (* 2 b) (cons b l)) l))))
               (all-rows (apply + sizes))
               (all-sizes (+ fixed (* per-row all-rows)))
               (info (device-memory-info device))
               (estimate `((step . ,step) (buffers . ,(cdr (assq 'buffers memory)))
                           (largest . ,(cdr (assq 'largest memory)))
                           (state . ,state) (needed . ,needed)
                           (all-sizes . ,(inexact->exact (round all-sizes))))))
          (if (not info)
              estimate
              (let* ((total (cdr (assq 'total info)))
                     (free (cdr (assq 'free info)))
                     (margin (max (* 64 1024 1024) (quotient total 50)))
                     (room (- free margin))
                     (estimate (append estimate `((total . ,total) (free . ,free) (margin . ,margin)))))
                (when (> needed room)
                  (let ((fit (batch-within room fixed per-row))
                        (fit-all (batch-within room fixed (* per-row (/ all-rows B)))))
                    (device-out-of-memory-error
                     'trm-device-memory-check device needed
                     (sprintf "training the TRM model (hidden size ~a) with batches of ~a problems"
                              (trm-config-hidden-dim config) B)
                     details: (sprintf "The supervision step's ~a buffers hold ~a, the largest ~a; the training state (parameters, AdamW moments~a, y and z) holds ~a. Including a margin of ~a for the driver, ~a."
                                       (cdr (assq 'buffers memory)) (device-bytes-text step)
                                       (device-bytes-text (cdr (assq 'largest memory)))
                                       (if ema? ", EMA" "") (device-bytes-text state)
                                       (device-bytes-text margin)
                                       (cond ((= fit 0) "not even a batch of one problem fits")
                                             ((= fit-all fit) (sprintf "a batch of at most about ~a problems fits" fit))
                                             (else (sprintf "a batch of at most about ~a problems fits, but only about ~a if the smaller batch sizes that halting leads to must fit as well (each size keeps its own buffers)"
                                                            fit fit-all)))))))
                (when (> all-sizes room)
                  (warning
                   (sprintf "trm-device-memory-check: a batch of ~a problems fits the device ~a, but a batch whose problems halt also runs at the smaller sizes ~a, each with its own buffers; all of them together need about ~a, more than the ~a free (less a margin of ~a). The run may fail when a batch first shrinks to a size whose buffers no longer fit. A batch of at most about ~a problems keeps all of them within the free memory."
                            B (device-label device)
                            (string-intersperse (map number->string (cdr sizes)) ", ")
                            (device-bytes-text (inexact->exact (round all-sizes)))
                            (device-bytes-text free) (device-bytes-text margin)
                            (batch-within room fixed (* per-row (/ all-rows B))))))
                estimate))))))

  (define (make-trm-trainer model
                            #!key
                            (learning-rate 1e-4)
                            (min-learning-rate 0.0)
                            (warmup-steps 0)
                            (total-steps #f)
                            (schedule #f)
                            (beta1 0.9)
                            (beta2 0.95)
                            (epsilon 1e-8)
                            (weight-decay 1.0)
                            (max-grad-norm 1.0)
                            (ema-decay 0.999)
                            (halt-loss-weight 1.0)
                            (halt-exploration 0.0)
                            (halt-exploration-rule 'per-step)
                            (cross-entropy 'softmax)
                            (rng #f)
                            (lambda-consistency 0.0)
                            (lambda-smoothness 0.0)
                            (gradient-monitor #f)
                            (update-monitor #f)
                            (learning-rate-scales '())
                            (max-update-ratio #f)
                            (max-update-ratio-steps #f)
                            (ce-loss-weight 1.0)
                            (initial-step 0)
                            (backend 'strict)
                            (device #f)
                            (fused-update #t))
    "A trainer for the TRM MODEL (from make-trm).

     The learning rate at optimizer step k (counted from 0) is
     (SCHEDULE k) when SCHEDULE is given.  Otherwise it rises linearly
     from 0 to LEARNING-RATE over WARMUP-STEPS steps and, when
     TOTAL-STEPS is given, then follows a cosine down to
     MIN-LEARNING-RATE at TOTAL-STEPS.  The optimizer is AdamW with
     BETA1, BETA2, EPSILON and WEIGHT-DECAY.  Gradients are scaled down
     to a global norm of at most MAX-GRAD-NORM (#f: no clipping).  An
     EMA of the parameters with decay EMA-DECAY is kept for evaluation
     (#f: none).  The loss of a supervision step is
       CE-LOSS-WEIGHT CE + HALT-LOSS-WEIGHT BCE
          + LAMBDA-CONSISTENCY consistency + LAMBDA-SMOOTHNESS smoothness
     (the TRM reference code weights the halting loss by 0.5).
     CROSS-ENTROPY selects the probabilities of the cross-entropy:
     'softmax, or 'stablemax (stablemax-cross-entropy-loss of
     nanograd-autograd), whose probabilities grow linearly in the logits
     and cannot saturate; the reference code trains Sudoku with it.  The
     predictions and the halting target do not depend on the choice,
     since both transforms preserve the order of the logits.
     INITIAL-STEP is the optimizer step count to start from, used when
     resuming from a checkpoint.

     BACKEND 'strict runs each supervision step on nanograd's strict
     tensors.  BACKEND 'am runs it as a compiled program (nanograd-trm-am):
     the same loss and gradients, computed by an SSA program on the
     array-morphisms backends registered, compiled once for each batch
     size the batch runs at (active problems padded to a power of two, at
     most the batch's size).  The halting target is then computed in the
     program, where a tie for the largest logit counts as correct; the
     statistics of the records are computed as on the strict path.  The
     consistency and smoothness terms are computed in the program as
     well, over the problems of the batch without the padding rows.

     DEVICE, a device of array-morphisms-device-array, trains on that
     device; it needs BACKEND 'am.  The parameters, the AdamW moments and
     the EMA parameters are copied to the device on the first batch and
     stay there; clipping, the optimizer step (with LEARNING-RATE-SCALES)
     and the EMA update run there, and so do the states y and z of a
     batch.  With FUSED-UPDATE true (the default), one call per
     supervision step computes the step, its gradients and the update
     (device-train-place of nanograd-device-train), so the gradients never
     leave the device; with FUSED-UPDATE #f, or with a GRADIENT-MONITOR,
     the step's call returns the gradients as device arrays and a
     separate update function takes them (make-device-train-state).  A supervision step reads back the halting
     logits, the halting targets and the scalars of its record, which the
     program computes (cell counts and state statistics over the active
     problems; a tie for the largest logit counts as correct).  A halted
     problem keeps its row, with zero weight, while the batch's padded
     size does not change; when it does, the active rows of y and z are
     gathered into the smaller size on the device.  The halts are decided
     on the host as without a device, with the same random draws.  The
     model's tensors, the optimizer and the EMA on the host are copies
     taken when trainer-sync! runs; trainer-model, trainer-optimizer,
     trainer-ema, trainer-eval-vars and save-trm-checkpoint run it first.
     MAX-UPDATE-RATIO (while its bound still acts: before
     MAX-UPDATE-RATIO-STEPS, counted from INITIAL-STEP) and UPDATE-MONITOR
     are not supported on a device,
     and a GRADIENT-MONITOR copies every step's gradients to the host,
     waiting for the device (a warning says so once).

     GRADIENT-MONITOR, when given, is a gradient monitor of
     nanograd-diagnostics (make-gradient-monitor).  It records the
     gradients of every supervision step before clipping, and each
     step record then carries the health check of that step.  The
     monitor is not part of the trainer's settings or checkpoints.

     UPDATE-MONITOR, when given, is an object with the operation
     record-update!.  It is called after every optimizer step (and EMA
     update) with the step count and the parameter tensors, so that
     consecutive calls see the parameters before and after one update.
     It is not part of the settings or checkpoints either.

     LEARNING-RATE-SCALES is a list of (PREFIX FACTOR) lists.  A
     parameter whose path (such as q-head/weight) starts with PREFIX
     takes FACTOR times the update the optimizer gives it, the first
     matching prefix winning; a factor 0 freezes the parameter.  The
     update is scaled after the optimizer's step, W_before + FACTOR
     (W - W_before), which for AdamW equals a learning rate FACTOR times
     as large for that parameter, weight decay included: the moments do
     not depend on the learning rate.
     MAX-UPDATE-RATIO, when a number r, then scales down the update of
     any parameter whose ||W - W_before|| exceeds r ||W_before||, to
     exactly that size; a parameter that is 0 before the step is left
     as it is.  With MAX-UPDATE-RATIO-STEPS, a count n, the bound holds
     for the optimizer steps 0 .. n - 1 only, and the trainer stops
     scaling after them.  Both keep a copy of the parameters for each
     step while they act, and neither does anything at their defaults.
     CE-LOSS-WEIGHT weights the cross-entropy in the loss (the records
     report the unweighted value).  Only the strict backend supports a
     weight other than 1.

     Halting exploration: a problem leaves the batch when its halting
     logit is positive and it has had at least its minimum number of
     steps.  The minimum is 1, except that with probability
     HALT-EXPLORATION it is drawn uniformly from 2 .. N_sup, from the
     generator RNG (from make-rng; #f: CHICKEN's global generator).
     HALT-EXPLORATION-RULE says when the minimum is drawn: 'per-step
     (the reference rule) draws a new minimum for every active problem
     at every supervision step, so a problem ready to halt at step s is
     held back with probability HALT-EXPLORATION (N_sup - s) / (N_sup -
     1), mostly for one step; 'per-problem draws it once per problem and
     batch, and holds the problem back to that step.  Without
     exploration a model that halts early is never trained on its later
     steps, and its answers can drift when all N_sup steps are run at
     evaluation.

     Operations:
       (trm-train-batch! trainer examples)
           trains on the list of trm-example records EXAMPLES, which
           must all have the model's sequence length, and returns one
           record per supervision step (see below)
       (trainer-model trainer), (trainer-optimizer trainer),
       (trainer-ema trainer) (#f without EMA),
       (trainer-step trainer)       optimizer steps taken so far
       (trainer-settings trainer)   the settings above, as an alist
       (trainer-eval-vars trainer)  the variables for evaluation: the
                                    model's variables with the EMA
                                    parameters, or the model's own
                                    variables without EMA
       (trainer-rng trainer)        the generator for halting
                                    exploration (#f: the global one)
       (trainer-device trainer)     DEVICE, or #f
       (trainer-eval-arrays trainer)
                                    on a device, the variables for
                                    evaluation as device arrays: an
                                    association list from the flat names
                                    of the variable tree's leaves
                                    (vars/params/...) to the EMA
                                    parameters, or the parameters without
                                    EMA, and the other leaves; #f without
                                    a device
       (trainer-sync! trainer)      on a device, copies the parameters,
                                    the optimizer state and the EMA to the
                                    host, waiting for the device; nothing
                                    without a device

     Each supervision step record is an association list with the keys
       supervision-step  s, from 1
       active            problems that took part in the step
       halted            of these, problems that leave the batch:
                         halting logit positive and minimum steps done
       halted-solved     of the halted problems, those whose answer is
                         right (the halting target of the step)
       loss ce halt-loss consistency smoothness
                         the loss and its unweighted parts
       cell-accuracy exact-accuracy
                         over the active problems, before the update
       grad-norm         global gradient norm before clipping
       learning-rate     the learning rate of the update
       y-rms z-rms       root mean square of the entries of the answer
                         and latent states the step passes on
       y-spread z-spread root mean square of their deviations from the
                         mean over the active problems (0: the state does
                         not depend on the problem)
       y-change z-change root mean square of their change in the step
       gradient-health   with a gradient monitor: the result of its
                         record-step! (healthy?, issues, and stats with
                         the norms of each parameter, in the order of
                         (parameters model))"
    (unless (trm? model)
      (error 'make-trm-trainer "not a TRM model" model))
    (unless (memq backend '(strict am))
      (error 'make-trm-trainer "backend must be strict or am" backend))
    (unless (memq halt-exploration-rule '(per-step per-problem))
      (error 'make-trm-trainer "halt-exploration-rule must be per-step or per-problem"
             halt-exploration-rule))
    (unless (memq cross-entropy '(softmax stablemax))
      (error 'make-trm-trainer "cross-entropy must be softmax or stablemax" cross-entropy))
    (when (and (eq? backend 'am) (not (= ce-loss-weight 1)))
      (error 'make-trm-trainer "the am backend does not support a cross-entropy weight"
             ce-loss-weight))
    (unless (and (list? learning-rate-scales)
                 (every (lambda (e) (and (list? e) (= (length e) 2)
                                         (string? (car e)) (real? (cadr e))))
                        learning-rate-scales))
      (error 'make-trm-trainer "learning-rate-scales must be a list of (prefix factor)"
             learning-rate-scales))
    (unless (or (not max-update-ratio) (and (real? max-update-ratio) (> max-update-ratio 0)))
      (error 'make-trm-trainer "max-update-ratio must be #f or positive" max-update-ratio))
    (unless (or (not max-update-ratio-steps)
                (and (integer? max-update-ratio-steps) (exact? max-update-ratio-steps)
                     (>= max-update-ratio-steps 0)))
      (error 'make-trm-trainer "max-update-ratio-steps must be #f or a count"
             max-update-ratio-steps))
    (when device
      (unless (device? device)
        (error 'make-trm-trainer "device: is not a device" device))
      (unless (eq? backend 'am)
        (error 'make-trm-trainer "device: trains with compiled supervision steps; give backend: 'am as well"))
      (when (and max-update-ratio (or (not max-update-ratio-steps) (< initial-step max-update-ratio-steps)))
        (error 'make-trm-trainer "max-update-ratio is not supported with device:, since the update runs on the device and the parameters before it are not kept; give max-update-ratio: #f, or start past max-update-ratio-steps"))
      (when update-monitor
        (error 'make-trm-trainer "update-monitor is not supported with device:, since it reads the parameters on the host after every update")))
    (let* ((config (trm-config model))
           (dtype (trm-config-dtype config))
           (L (trm-config-seq-len config))
           (n-sup (trm-config-n-sup config))
           (params (parameters model))
           (factors (update-factors model params learning-rate-scales))
           (scaled? (any (lambda (f) (not (= f 1))) factors))
           (optimizer (make-adamw params learning-rate: learning-rate
                                  beta1: beta1 beta2: beta2 epsilon: epsilon
                                  weight-decay: weight-decay))
           (ema (and ema-decay (make-ema params decay: ema-decay)))
           (eval-vars (if ema
                          (make-vars (tree-replace-leaves (vars-params (trm-vars model))
                                                          (ema-get-params ema))
                                     (vars-state (trm-vars model)))
                          (trm-vars model)))
           (learning-rate-at (or schedule
                                 (default-schedule learning-rate min-learning-rate
                                                   warmup-steps total-steps)))
           (step initial-step)
           (settings `((learning-rate . ,learning-rate)
                       (min-learning-rate . ,min-learning-rate)
                       (warmup-steps . ,warmup-steps)
                       (total-steps . ,total-steps)
                       (custom-schedule . ,(and schedule #t))
                       (beta1 . ,beta1)
                       (beta2 . ,beta2)
                       (epsilon . ,epsilon)
                       (weight-decay . ,weight-decay)
                       (max-grad-norm . ,max-grad-norm)
                       (ema-decay . ,ema-decay)
                       (halt-loss-weight . ,halt-loss-weight)
                       (halt-exploration . ,halt-exploration)
                       (halt-exploration-rule . ,halt-exploration-rule)
                       (cross-entropy . ,cross-entropy)
                       (lambda-consistency . ,lambda-consistency)
                       (lambda-smoothness . ,lambda-smoothness)
                       (learning-rate-scales . ,learning-rate-scales)
                       (max-update-ratio . ,max-update-ratio)
                       (max-update-ratio-steps . ,max-update-ratio-steps)
                       (ce-loss-weight . ,ce-loss-weight)
                       (backend . ,backend)))
           ;; The compiled supervision step of the am backend, made on
           ;; first use.
           (am-step #f)
           ;; With a device: the training state, made on the first batch;
           ;; the step's bindings placed there; the row gather of y and z;
           ;; the initial states by batch size, ((B y0 . z0) ...);
           ;; whether the gradient monitor's warning was given; and whether
           ;; the update runs inside the step's call.
           (dstate #f)
           (placed #f)
           (row-gather #f)
           (initial-states '())
           (monitor-warned? #f)
           (fused? (and fused-update (not gradient-monitor))))

      ;; The loss of one supervision step over the problems EXAMPLES, the
      ;; step's statistics, and per problem 1 if it is solved, else 0.  Each problem's cross-entropy is the
      ;; weighted mean over its positions; the batch takes the mean
      ;; over problems.  This is one weighted sum over all rows of the
      ;; (B L, V) logits, with row weight w / (sum of the problem's
      ;; weights * B).
      (define (supervision-loss examples logits q history)
        (let* ((B (length examples))
               (V (trm-config-vocab-size config))
               (predicted (predictions logits))
               (row-weights
                (append-map (lambda (e)
                              (let* ((w (position-weights e))
                                     (total (apply + w)))
                                (map (lambda (wi)
                                       (if (zero? total) 0.0 (/ wi (* total B))))
                                     w)))
                            examples))
               (rows (reshape logits (list (* B L) V)))
               (targets (constant dtype (append-map trm-example-targets examples)
                                  (list (* B L))))
               (mask (list->dtype-vector dtype row-weights))
               (ce (case cross-entropy
                     ((softmax) (cross-entropy-loss rows targets from-logits: #t
                                                    reduction: 'sum mask: mask))
                     ((stablemax) (stablemax-cross-entropy-loss rows targets
                                                                reduction: 'sum mask: mask)))))
          (let loop ((es examples) (ps predicted) (counted 0) (correct 0) (solved '()))
            (if (pair? es)
                (let-values (((c k all?) (score (car es) (car ps))))
                  (loop (cdr es) (cdr ps) (+ counted c) (+ correct k)
                        (cons (if all? 1 0) solved)))
                (let* ((solved (reverse solved))
                       (halt-loss (binary-cross-entropy-with-logits
                                   q (constant dtype solved (list B))))
                       (consistency (and (> lambda-consistency 0)
                                         (consistency-loss history)))
                       (smoothness (and (> lambda-smoothness 0)
                                        (smoothness-loss history)))
                       (total (fold (lambda (term acc) (if term (add acc term) acc))
                                    (add (if (= ce-loss-weight 1) ce (scale-op ce ce-loss-weight))
                                         (scale-op halt-loss halt-loss-weight))
                                    (list (and consistency
                                               (scale-op consistency lambda-consistency))
                                          (and smoothness
                                               (scale-op smoothness lambda-smoothness))))))
                  (values total
                          `((loss . ,(scalar-value total))
                            (ce . ,(scalar-value ce))
                            (halt-loss . ,(scalar-value halt-loss))
                            (consistency . ,(if consistency (scalar-value consistency) 0.0))
                            (smoothness . ,(if smoothness (scalar-value smoothness) 0.0))
                            (cell-accuracy . ,(ratio correct counted))
                            (exact-accuracy . ,(ratio (apply + solved) B)))
                          solved))))))

      ;; Clips, steps the optimizer (scaling its updates when asked) and
      ;; the EMA, clears the gradients.  Returns the gradient norm before
      ;; clipping and the learning rate.
      (define (update!)
        (let* ((norm (if max-grad-norm
                         (clip-gradients-by-norm! params max-grad-norm)
                         (compute-gradient-norm params)))
               (lr (learning-rate-at step))
               (ratio (and max-update-ratio
                           (or (not max-update-ratio-steps) (< step max-update-ratio-steps))
                           max-update-ratio))
               (adjust? (or ratio scaled?)))
          (let ((before (and adjust? (map (lambda (p) (data-copy (tensor-data p))) params))))
            (set-learning-rate! optimizer lr)
            (step! optimizer)
            (when adjust? (adjust-updates! params before factors ratio)))
          (when ema (ema-update! ema params))
          (zero-grad-layer! model)
          (set! step (+ step 1))
          (when update-monitor (record-update! update-monitor step params))
          (values norm lr)))

      (define (minimum-halt-step)
        ;; 1, or with probability halt-exploration a step from 2 .. N_sup.
        (if (and (> halt-exploration 0) (> n-sup 1)
                 (< (rng-uniform rng) halt-exploration))
            (+ 2 (min (- n-sup 2) (inexact->exact (floor (* (- n-sup 1) (rng-uniform rng))))))
            1))

      ;; The minimum halting steps of the problems ACTIVE at step S, given
      ;; those drawn before (MIN-STEPS, one per active problem).
      (define (minimum-halt-steps active min-steps s)
        (if (or (eq? halt-exploration-rule 'per-problem) (= s 1))
            min-steps
            (map (lambda (e) (minimum-halt-step)) active)))

      ;; One supervision step on the problems ACTIVE with the states Y and
      ;; Z, leaving the gradients in the parameters.  Returns the next
      ;; states, the halting logits, the step's statistics and per
      ;; problem 1 if it is solved, else 0.  LARGEST is the size of the
      ;; batch, the largest size the am backend pads to.
      (define (supervision-step! active y z largest)
        (case backend
          ((strict)
           (let-values (((y-next z-next logits q history)
                         (trm-deep-recursion/history
                          model (trm-embed model (map trm-example-tokens active)) y z)))
             (let-values (((loss stats solved) (supervision-loss active logits q history)))
               (backward! loss)
               (values y-next z-next q stats solved))))
          ((am)
           (unless am-step
             (set! am-step (make-trm-train-function model halt-loss-weight: halt-loss-weight
                                                    cross-entropy: cross-entropy
                                                    lambda-consistency: lambda-consistency
                                                    lambda-smoothness: lambda-smoothness)))
           (let* ((out (trm-am-train-step am-step model
                                          (map trm-example-tokens active)
                                          (map trm-example-targets active)
                                          (map position-weights active)
                                          y z largest: largest))
                  (value (lambda (name) (scalar-value (cdr (assq name out))))))
             (let-values (((counted correct solved)
                           (batch-score active (predictions (cdr (assq 'logits out))))))
               (values (cdr (assq 'y out)) (cdr (assq 'z out)) (cdr (assq 'q out))
                       `((loss . ,(value 'loss))
                         (ce . ,(value 'ce))
                         (halt-loss . ,(value 'halt-loss))
                         (consistency . ,(value 'consistency))
                         (smoothness . ,(value 'smoothness))
                         (cell-accuracy . ,(ratio correct counted))
                         (exact-accuracy . ,(ratio (apply + solved) (length active))))
                       solved))))))

      ;;; Training on a device

      (define (device-state!)
        (unless dstate
          (set! dstate (make-device-train-state
                        device `((vars . ,(trm-vars model))) optimizer
                        max-grad-norm: max-grad-norm grad-norm: #t ema-decay: ema-decay
                        ema-init: (if ema (am-binding-leaves (cons 'vars eval-vars)) '())
                        learning-rate-scales: learning-rate-scales
                        name: 'trm-update)))
        dstate)

      ;; The trainer's step count at the last sync, so that a sync after
      ;; no update copies nothing.
      (define synced-at #f)

      (define (sync!)
        (when (and dstate (not (eqv? synced-at step)))
          (set! synced-at step)
          (device-train-sync! dstate)
          (when ema
            (let ((targets (am-binding-leaves (cons 'vars eval-vars))))
              (for-each (lambda (e) (device-get (cdr e) into: (tensor-data (cdr (assq (car e) targets)))))
                        (device-train-ema-arrays dstate))))))

      (define (eval-arrays)
        (let* ((st (device-state!))
               (emas (device-train-ema-arrays st)))
          (map (lambda (a) (or (assq (car a) emas) a)) (device-train-arrays st))))

      ;; Fresh device arrays holding the initial states of B problems.
      (define (initial-device-states B)
        (let ((e (or (assv B initial-states)
                     (let-values (((y0 z0) (trm-initial-state model batch-size: B)))
                       (let ((e (cons B (cons (device-put (tensor-array y0) device label: "initial y")
                                              (device-put (tensor-array z0) device label: "initial z")))))
                         (set! initial-states (cons e initial-states))
                         e)))))
          (values (device-copy (cadr e) label: "y") (device-copy (cddr e) label: "z"))))

      ;; Copies the gradients GRADS (flat names to device arrays) into the
      ;; gradients of the model's parameters, for the gradient monitor.
      (define (install-host-gradients! grads)
        (unless monitor-warned?
          (set! monitor-warned? #t)
          (warning "make-trm-trainer: the gradient monitor copies the gradients of every supervision step from the device to the host, waiting for the device"))
        (for-each (lambda (l)
                    (let ((g (assq (car l) grads)))
                      (when g
                        (let* ((t (cdr l))
                               (n (apply * (tensor-shape t)))
                               (current (tensor-grad t))
                               (v (if (and current (= (vlength current) n))
                                      current
                                      (if (eq? (tensor-dtype t) 'f32) (make-f32vector n) (make-f64vector n)))))
                          (device-get (cdr g) into: v)
                          (unless (eq? v current) (set-grad! t v))))))
                  (am-binding-leaves (cons 'vars (trm-vars model)))))

      (define step-fetch
        '(loss ce halt-loss consistency smoothness q solved cell-count cell-correct
          y-rms y-spread y-change z-rms z-spread z-change))

      ;; One supervision step on a device: the problems ACTIVE at rows
      ;; POSITIONS of a batch of ROWS rows, with the states Y and Z (device
      ;; arrays of ROWS rows).  Queues the step and the update, and takes
      ;; the fetched values.  Returns the next states (device arrays), the
      ;; halting logits and targets of the active problems, the record's
      ;; statistics, the learning rate, the gradient norm (an array
      ;; future) and the gradient monitor's record.
      (define (device-supervision-step! active positions rows y z)
        (unless am-step
          (set! am-step (make-trm-train-function model halt-loss-weight: halt-loss-weight
                                                 cross-entropy: cross-entropy
                                                 lambda-consistency: lambda-consistency
                                                 lambda-smoothness: lambda-smoothness
                                                 donate: '((y . y) (z . z))
                                                 statistics?: #t)))
        (let* ((st (device-state!))
               (bindings (trm-am-train-bindings model (map trm-example-tokens active) y z
                                                (map trm-example-targets active)
                                                (map position-weights active)
                                                rows: rows positions: positions))
               (batch (filter (lambda (b) (memq (car b) '(tokens targets row-weights counted valid)))
                              bindings)))
          (unless placed
            (set! placed (if fused?
                             (device-train-place st am-step bindings)
                             (am-function-place am-step bindings device arrays: (device-train-arrays st)))))
          (let*-values (((lr) (learning-rate-at step))
                        ((outs grads norm)
                         (if fused?
                             (let-values (((outs norm completion)
                                           (device-train-step/async! st placed fetch: step-fetch learning-rate: lr
                                                                     replace: (append `((y . ,y) (z . ,z)) batch))))
                               (values outs '() norm))
                             (let-values (((outs grads completion)
                                           (am-function-call/async am-step placed fetch: step-fetch
                                                                   replace: (append (device-train-arrays st)
                                                                                    `((y . ,y) (z . ,z))
                                                                                    batch))))
                               (when gradient-monitor (install-host-gradients! grads))
                               (values outs grads #f)))))
            (let* ((health (and gradient-monitor (record-step! gradient-monitor step params)))
                   (norm (if fused? norm (device-train-update! st grads learning-rate: lr))))
              (for-each (lambda (g) (device-array-free! (cdr g))) grads)
              (for-each (lambda (o)
                          (unless (or (memq (car o) step-fetch) (memq (car o) '(y z)))
                            (when (device-array? (cdr o)) (device-array-free! (cdr o)))))
                        outs)
              (set! step (+ step 1))
              (let* ((taken (lambda (name) (morphism->srfi4 (future-value (cdr (assq name outs))))))
                     (value (lambda (name) (vref (taken name) 0)))
                     (q-rows (taken 'q))
                     (solved-rows (taken 'solved))
                     (q (map (lambda (p) (vref q-rows p)) positions))
                     (solved (map (lambda (p) (if (> (vref solved-rows p) 0.5) 1 0)) positions)))
                (values (cdr (assq 'y outs)) (cdr (assq 'z outs)) q solved
                        `((loss . ,(value 'loss))
                          (ce . ,(value 'ce))
                          (halt-loss . ,(value 'halt-loss))
                          (consistency . ,(value 'consistency))
                          (smoothness . ,(value 'smoothness))
                          (cell-accuracy . ,(ratio (value 'cell-correct) (value 'cell-count)))
                          (exact-accuracy . ,(ratio (apply + solved) (length active))))
                        lr norm health
                        (map (lambda (name) (cons name (value name)))
                             '(y-rms z-rms y-spread z-spread y-change z-change))))))))

      (define (device-train-batch! examples)
        (unless row-gather (set! row-gather (make-device-row-gather '(y z) name: 'trm-row-gather)))
        (let ((B (length examples)))
          (let-values (((y0 z0) (initial-device-states B)))
            (let loop ((s 1) (active examples) (positions (iota B)) (rows B) (y y0) (z z0)
                       (records '())
                       (min-steps (map (lambda (e) (minimum-halt-step)) examples)))
              (if (or (> s n-sup) (null? active))
                  (begin
                    (device-array-free! y)
                    (device-array-free! z)
                    ;; The gradient norms are taken last, so that no update
                    ;; is waited for while the batch runs.
                    (map (lambda (r)
                           (map (lambda (e)
                                  (if (eq? (car e) 'grad-norm)
                                      (cons 'grad-norm (vref (morphism->srfi4 (future-value (cdr e))) 0))
                                      e))
                                r))
                         (reverse records)))
                  (let-values (((y z q solved stats lr norm health state-stats)
                                (device-supervision-step! active positions rows y z)))
                    (let* ((mins (minimum-halt-steps active min-steps s))
                           (halts (map (lambda (q m) (and (positive? q) (>= s m))) q mins))
                           (kept (filter-map (lambda (h p) (and (not h) p)) halts positions))
                           (n (length kept))
                           (next-rows (if (zero? n) rows (trm-am-bucket-size n B)))
                           (record (append `((supervision-step . ,s)
                                             (active . ,(length active))
                                             (halted . ,(count identity halts))
                                             (halted-solved
                                              . ,(count (lambda (h k) (and h (= k 1))) halts solved)))
                                           stats
                                           `((grad-norm . ,norm)
                                             (learning-rate . ,lr))
                                           state-stats
                                           (if health `((gradient-health . ,health)) '()))))
                      (let-values (((y z positions)
                                    (if (< next-rows rows)
                                        (let ((out (row-gather `((y . ,y) (z . ,z))
                                                               (append kept (make-list (- next-rows n) (car kept))))))
                                          (device-array-free! y)
                                          (device-array-free! z)
                                          (values (cdr (assq 'y out)) (cdr (assq 'z out)) (iota n)))
                                        (values y z kept))))
                        (loop (+ s 1)
                              (filter-map (lambda (h e) (and (not h) e)) halts active)
                              positions next-rows y z
                              (cons record records)
                              (filter-map (lambda (h m) (and (not h) m)) halts mins))))))))))

      (define (train-batch! examples)
        (for-each (lambda (e)
                    (unless (trm-example? e)
                      (error 'trm-train-batch! "not a trm-example" e))
                    (unless (= (length (trm-example-tokens e)) L)
                      (error 'trm-train-batch! "problem length differs from seq-len"
                             (length (trm-example-tokens e)) L)))
                  examples)
        (if device
            (device-train-batch! examples)
        (let-values (((y0 z0) (trm-initial-state model batch-size: (length examples))))
          (let loop ((s 1) (active examples) (y y0) (z z0) (records '())
                     (min-steps (map (lambda (e) (minimum-halt-step)) examples)))
            (if (or (> s n-sup) (null? active))
                (reverse records)
                (let-values (((y-next z-next q stats solved)
                              (supervision-step! active y z (length examples))))
                  (let-values (((y-rms y-spread y-change) (state-statistics y-next y))
                               ((z-rms z-spread z-change) (state-statistics z-next z)))
                    (let*-values (((health) (and gradient-monitor
                                                 (record-step! gradient-monitor step params)))
                                  ((norm lr) (update!))
                                  ((mins) (minimum-halt-steps active min-steps s))
                                  ((halts) (map (lambda (q m) (and (positive? q) (>= s m)))
                                                (dtype-vector->list dtype (tensor-data q))
                                                mins))
                                  ((keep) (filter-map (lambda (h i) (and (not h) i))
                                                      halts (iota (length active)))))
                      (loop (+ s 1)
                            (filter-map (lambda (h e) (and (not h) e)) halts active)
                            (select-examples y-next keep)
                            (select-examples z-next keep)
                            (cons (append `((supervision-step . ,s)
                                            (active . ,(length active))
                                            (halted . ,(count identity halts))
                                            (halted-solved
                                             . ,(count (lambda (h k) (and h (= k 1))) halts solved)))
                                          stats
                                          `((grad-norm . ,norm)
                                            (learning-rate . ,lr)
                                            (y-rms . ,y-rms) (z-rms . ,z-rms)
                                            (y-spread . ,y-spread) (z-spread . ,z-spread)
                                            (y-change . ,y-change) (z-change . ,z-change))
                                          (if health `((gradient-health . ,health)) '()))
                                  records)
                            (filter-map (lambda (h m) (and (not h) m)) halts mins))))))))))

      (object
       ((trm-trainer? self) #t)
       ((trainer-model self) (sync!) model)
       ((trainer-optimizer self) (sync!) optimizer)
       ((trainer-ema self) (sync!) ema)
       ((trainer-step self) step)
       ((trainer-settings self) settings)
       ((trainer-eval-vars self) (sync!) eval-vars)
       ((trainer-rng self) rng)
       ((trainer-device self) device)
       ((trainer-eval-arrays self) (and device (eval-arrays)))
       ((trainer-sync! self) (sync!))
       ((trm-train-batch! self examples) (train-batch! examples)))))

  ;;; ==================================================================
  ;;; Evaluation
  ;;; ==================================================================

  (define (halt-logit-threshold probability)
    "The halting logit above which a problem halts when it must be
     solved with more than PROBABILITY (between 0 and 1, exclusive):
     log(p / (1 - p)), 0 for 0.5."
    (unless (and (real? probability) (< 0 probability 1))
      (error 'halt-logit-threshold "the halting threshold must lie between 0 and 1"
             probability))
    (if (= probability 0.5) 0.0 (log (/ probability (- 1 probability)))))

  (define (trm-evaluate model examples #!key (vars #f) (n-sup #f) (trace? #f)
                        (confidence? #f) (halt-threshold 0.5) (backend 'strict) (arrays #f))
    "Evaluates MODEL on the list of trm-example records EXAMPLES as one
     batch, with the variables VARS (default the model's own; pass
     (trainer-eval-vars trainer) for the EMA parameters).  Every problem
     runs all N-SUP supervision steps (default the configuration's
     N_sup), whatever its halting logit, and no gradient graph is built.

     BACKEND 'am runs each deep recursion as a compiled program
     (nanograd-trm-am), compiled once per model and number of problems;
     'strict (the default) runs it on strict tensors.  With BACKEND 'am,
     ARRAYS, when given, runs it on a device instead, with the variables
     held there: an association list from the flat names of the leaves of
     the model's variable tree to device arrays of one device, such as
     (trainer-eval-arrays trainer).  The states stay on the device; only
     the logits and the halting logits of each step are copied back.

     A problem halts at the first step whose halting probability
     sigmoid(q) exceeds HALT-THRESHOLD; the default 0.5 is the rule of
     training, q > 0.  A higher threshold trades more steps for fewer
     problems halted before they are solved.

     Returns an association list:
       cell-accuracy        counted positions predicted correctly after
                            the last step, over all problems
       exact-accuracy       problems with every counted position correct
                            after the last step
       halted-exact-accuracy
                            the same, taking each problem's prediction at
                            the step where it would have halted (the
                            last step when it never would)
       halt-steps           per problem, the first step whose halting
                            probability exceeds HALT-THRESHOLD, or #f
       step-exact-accuracy  exact accuracy after each step, in order
       halt-logits          the halting logit of every problem after each
                            step: a list over steps of lists over problems
       step-solved          whether each problem is solved after each step,
                            in the same layout
       trace                with TRACE? true, the predicted tokens after
                            each step: a list over steps of lists over
                            problems; otherwise #f
       confidence           with CONFIDENCE? true, the probability of each
                            predicted token after each step (its softmax
                            over the vocabulary), in the layout of trace;
                            otherwise #f"
    (unless (memq backend '(strict am))
      (error 'trm-evaluate "backend must be strict or am" backend))
    (when (and arrays (not (eq? backend 'am)))
      (error 'trm-evaluate "arrays: runs the compiled evaluation; give backend: 'am as well"))
    (when (and arrays (not (and (pair? arrays) (every (lambda (a) (and (pair? a) (device-array? (cdr a)))) arrays))))
      (error 'trm-evaluate "arrays: must be an association list from flat names to device arrays"))
    (let* ((config (trm-config model))
           (n-sup (or n-sup (trm-config-n-sup config)))
           (q-threshold (halt-logit-threshold halt-threshold))
           (frozen (vars-map detach (or vars (trm-vars model))))
           (B (length examples))
           (token-lists (map trm-example-tokens examples))
           (x (and (eq? backend 'strict) (trm-embed model token-lists vars: frozen)))
           (am-eval (and (eq? backend 'am) (trm-am-eval-function model)))
           (on-device #f)
           (recursion (lambda (y z)
                        (cond (on-device
                               (let-values (((logits q) ((car on-device)))) (values y z logits q)))
                              (am-eval
                               (trm-am-deep-recursion am-eval (or vars (trm-vars model)) token-lists y z))
                              (else (trm-deep-recursion model x y z vars: frozen)))))
           (exact (lambda (predicted)
                    (map (lambda (e p)
                           (let-values (((c k all?) (score e p))) all?))
                         examples predicted))))
      (let-values (((y0 z0) (trm-initial-state model batch-size: B vars: frozen)))
        (when arrays
          (let-values (((next free!) (trm-am-device-evaluation am-eval model arrays
                                                               (device-array-device (cdar arrays))
                                                               token-lists y0 z0)))
            (set! on-device (cons next free!))))
        (let loop ((s 1) (y y0) (z z0)
                   (halt-steps (make-list B #f))
                   (halt-exact (make-list B #f))
                   (step-accuracy '())
                   (trace '())
                   (confidence '())
                   (logits-by-step '())
                   (solved-by-step '())
                   (last-predicted #f))
          (if (> s n-sup)
              (let ((final-exact (begin (when on-device ((cdr on-device)))
                                        (exact last-predicted))))
                (let count-cells ((es examples) (ps last-predicted) (counted 0) (correct 0))
                  (if (pair? es)
                      (let-values (((c k all?) (score (car es) (car ps))))
                        (count-cells (cdr es) (cdr ps) (+ counted c) (+ correct k)))
                      `((cell-accuracy . ,(ratio correct counted))
                        (exact-accuracy . ,(ratio (count identity final-exact) B))
                        (halted-exact-accuracy
                         . ,(ratio (count identity
                                          (map (lambda (h he fe) (if h he fe))
                                               halt-steps halt-exact final-exact))
                                   B))
                        (halt-steps . ,halt-steps)
                        (step-exact-accuracy . ,(reverse step-accuracy))
                        (halt-logits . ,(reverse logits-by-step))
                        (step-solved . ,(reverse solved-by-step))
                        (trace . ,(and trace? (reverse trace)))
                        (confidence . ,(and confidence? (reverse confidence)))))))
              (let-values (((y z logits q) (recursion y z)))
                (let* ((predicted (predictions logits))
                       (exact-now (exact predicted))
                       (q-values (dtype-vector->list (tensor-dtype q) (tensor-data q)))
                       (halting (map (lambda (q) (> q q-threshold)) q-values))
                       (first-halt? (map (lambda (h prev) (and h (not prev)))
                                         halting halt-steps)))
                  (loop (+ s 1) y z
                        (map (lambda (first? prev) (if first? s prev)) first-halt? halt-steps)
                        (map (lambda (first? prev now) (if first? now prev))
                             first-halt? halt-exact exact-now)
                        (cons (ratio (count identity exact-now) B) step-accuracy)
                        (if trace? (cons predicted trace) trace)
                        (if confidence? (cons (confidences logits) confidence) confidence)
                        (cons q-values logits-by-step)
                        (cons exact-now solved-by-step)
                        predicted))))))))

  ;;; ==================================================================
  ;;; Checkpoints
  ;;; ==================================================================

  (define trm-checkpoint-format 'nanograd-trm-checkpoint)
  (define trm-checkpoint-version 1)

  (define (ema-params-vars model ema)
    (make-vars (tree-replace-leaves (vars-params (trm-vars model)) (ema-get-params ema))
               '()))

  (define (save-trm-checkpoint filepath trainer #!key (extra '()))
    "Writes the state of TRAINER and its model to FILEPATH as one CBOR
     data item: the configuration, the variables, the EMA parameters,
     the optimizer state and moments, the trainer's settings and step
     count, and the state of its halting-exploration generator.  EXTRA is any further CBOR-serializable data to keep
     with them, such as a random seed or a position in the data.  A
     trainer on a device copies its state to the host first
     (trainer-sync!)."
    (trainer-sync! trainer)
    (let ((model (trainer-model trainer))
          (optimizer (trainer-optimizer trainer))
          (ema (trainer-ema trainer)))
      (write-cbor-file
       filepath
       `((format . ,trm-checkpoint-format)
         (version . ,trm-checkpoint-version)
         (config . ,(trm-config->alist (trm-config model)))
         (variables . ,(vars->serializable (trm-vars model)))
         (ema . ,(and ema (vars->serializable (ema-params-vars model ema))))
         (optimizer . ,(optimizer->serializable optimizer))
         (trainer . ((step . ,(trainer-step trainer))
                     (settings . ,(trainer-settings trainer))
                     (rng . ,(and (trainer-rng trainer) (rng-state (trainer-rng trainer))))))
         (extra . ,extra)))))

  ;; Trainer settings that checkpoints saved before them do not hold.
  (define later-settings
    '(backend learning-rate-scales max-update-ratio max-update-ratio-steps ce-loss-weight
      halt-exploration-rule cross-entropy))

  ;; Values of later settings that differ from the trainer's default,
  ;; for checkpoints saved before the setting existed.
  (define settings-before-default
    '((backend . strict) (halt-exploration-rule . per-problem)))

  (define (load-trm-checkpoint filepath #!key (schedule #f) (gradient-monitor #f)
                               (update-monitor #f) (overrides '()) (device #f))
    "Reads a checkpoint written by save-trm-checkpoint and returns two
     values: a trainer in the saved state, whose model is
     (trainer-model trainer), and the extra data.  A trainer that used
     its own learning-rate schedule needs it again as SCHEDULE.  The
     trainer records its gradients in GRADIENT-MONITOR and its updates
     in UPDATE-MONITOR when given, and trains on DEVICE when given (see
     make-trm-trainer; the checkpoint's backend must then be am, or be
     given as an override).
     OVERRIDES is an association list of trainer settings that replace
     the saved ones, for example ((total-steps . 16000)) to extend the
     cosine decay of a run that is trained further, or ((backend . am))
     to continue it on compiled supervision steps; the step count, the
     optimizer state and the EMA are kept.  The settings backend,
     learning-rate-scales, max-update-ratio, max-update-ratio-steps,
     ce-loss-weight, halt-exploration-rule and cross-entropy may be given
     for checkpoints saved before they existed.  Such checkpoints load
     with the behaviour they were trained with: backend 'strict,
     halt-exploration-rule 'per-problem and softmax cross-entropy."
    (let* ((ckpt (read-checkpoint filepath
                                  format: trm-checkpoint-format
                                  version: trm-checkpoint-version))
           (config (alist->trm-config (checkpoint-ref ckpt 'config)))
           (template (trm-vars (make-trm config rng: (make-rng 0))))
           (model (make-trm config vars: (serializable->vars (checkpoint-ref ckpt 'variables)
                                                             template)))
           (trainer-data (checkpoint-ref ckpt 'trainer))
           (saved (checkpoint-ref trainer-data 'settings))
           (settings (begin
                       (for-each (lambda (entry)
                                   ;; Settings added later may be given for
                                   ;; checkpoints saved before them.
                                   (unless (or (memq (car entry) later-settings)
                                               (and (assq (car entry) saved)
                                                    (not (eq? (car entry) 'custom-schedule))))
                                     (error 'load-trm-checkpoint
                                            "not a trainer setting" (car entry))))
                                 overrides)
                       (let ((saved (append saved
                                            (remove (lambda (entry) (assq (car entry) saved))
                                                    settings-before-default))))
                         (append
                          (map (lambda (entry) (or (assq (car entry) overrides) entry))
                               saved)
                          (filter (lambda (entry)
                                    (and (memq (car entry) later-settings)
                                         (not (assq (car entry) saved))))
                                  overrides)))))
           (custom? (checkpoint-ref settings 'custom-schedule)))
      (when (and custom? (not schedule))
        (error 'load-trm-checkpoint
               "the checkpoint was trained with its own schedule; pass it as schedule:"))
      (let* ((keywords (append-map (lambda (entry)
                                     (if (eq? (car entry) 'custom-schedule)
                                         '()
                                         (list (string->keyword (symbol->string (car entry)))
                                               (cdr entry))))
                                   settings))
             (rng-data (checkpoint-ref trainer-data 'rng))
             (trainer (apply make-trm-trainer model
                             initial-step: (checkpoint-ref trainer-data 'step)
                             schedule: schedule
                             gradient-monitor: gradient-monitor
                             update-monitor: update-monitor
                             device: device
                             rng: (and rng-data (rng-from-state rng-data))
                             keywords)))
        (restore-optimizer! (trainer-optimizer trainer) (checkpoint-ref ckpt 'optimizer))
        (let ((ema (trainer-ema trainer))
              (saved (checkpoint-ref ckpt 'ema)))
          (when (and ema saved)
            (load-vars! (ema-params-vars model ema) saved)))
        (values trainer (or (checkpoint-ref ckpt 'extra) '())))))

) ;; end module

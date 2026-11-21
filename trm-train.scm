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

(module nanograd-trm-train
  (
   ;; Examples
   trm-example trm-example? make-trm-example
   trm-example-tokens trm-example-targets trm-example-mask

   ;; Trainer
   make-trm-trainer trm-trainer?
   trainer-model trainer-optimizer trainer-ema trainer-step
   trainer-settings trainer-eval-vars
   trm-train-batch!

   ;; Evaluation
   trm-evaluate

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
   (only cbor write-cbor-file read-cbor-file)
   nanograd-autograd
   nanograd-spec
   (only nanograd-optimizer make-adamw step! set-learning-rate! get-learning-rate
         optimizer-state optimizer-buffers load-optimizer-state!)
   (only nanograd-training make-constant-schedule make-linear-warmup-schedule
         make-cosine-schedule clip-gradients-by-norm! compute-gradient-norm)
   (only nanograd-ema make-ema ema-update! ema-get-params)
   (only nanograd-self-supervised-losses consistency-loss smoothness-loss)
   (only nanograd-gradient-detach detach)
   nanograd-trm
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

  ;;; ==================================================================
  ;;; Trainer
  ;;; ==================================================================

  (define-predicate trm-trainer?)
  (define-operation (trainer-model trainer))
  (define-operation (trainer-optimizer trainer))
  (define-operation (trainer-ema trainer))
  (define-operation (trainer-step trainer))
  (define-operation (trainer-settings trainer))
  (define-operation (trainer-eval-vars trainer))
  (define-operation (trm-train-batch! trainer examples))

  (define (default-schedule learning-rate min-learning-rate warmup-steps total-steps)
    (cond (total-steps
           (make-cosine-schedule learning-rate min-learning-rate total-steps
                                 warmup-steps: warmup-steps))
          ((> warmup-steps 0)
           (make-linear-warmup-schedule 0.0 learning-rate warmup-steps))
          (else (make-constant-schedule learning-rate))))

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
                            (lambda-consistency 0.0)
                            (lambda-smoothness 0.0)
                            (initial-step 0))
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
       CE + HALT-LOSS-WEIGHT BCE
          + LAMBDA-CONSISTENCY consistency + LAMBDA-SMOOTHNESS smoothness
     INITIAL-STEP is the optimizer step count to start from, used when
     resuming from a checkpoint.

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

     Each supervision step record is an association list with the keys
       supervision-step  s, from 1
       active            problems that took part in the step
       halted            of these, problems whose halting logit was
                         positive; they leave the batch
       loss ce halt-loss consistency smoothness
                         the loss and its unweighted parts
       cell-accuracy exact-accuracy
                         over the active problems, before the update
       grad-norm         global gradient norm before clipping
       learning-rate     the learning rate of the update"
    (unless (trm? model)
      (error 'make-trm-trainer "not a TRM model" model))
    (let* ((config (trm-config model))
           (dtype (trm-config-dtype config))
           (L (trm-config-seq-len config))
           (n-sup (trm-config-n-sup config))
           (params (parameters model))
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
                       (lambda-consistency . ,lambda-consistency)
                       (lambda-smoothness . ,lambda-smoothness))))

      ;; The loss of one supervision step over the problems EXAMPLES, and
      ;; the step's statistics.  Each problem's cross-entropy is the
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
               (ce (cross-entropy-loss (reshape logits (list (* B L) V))
                                       (constant dtype (append-map trm-example-targets examples)
                                                 (list (* B L)))
                                       from-logits: #t reduction: 'sum
                                       mask: (list->dtype-vector dtype row-weights))))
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
                                    (add ce (scale-op halt-loss halt-loss-weight))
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
                            (exact-accuracy . ,(ratio (apply + solved) B)))))))))

      ;; Clips, steps the optimizer and the EMA, clears the gradients.
      ;; Returns the gradient norm before clipping and the learning rate.
      (define (update!)
        (let ((norm (if max-grad-norm
                        (clip-gradients-by-norm! params max-grad-norm)
                        (compute-gradient-norm params)))
              (lr (learning-rate-at step)))
          (set-learning-rate! optimizer lr)
          (step! optimizer)
          (when ema (ema-update! ema params))
          (zero-grad-layer! model)
          (set! step (+ step 1))
          (values norm lr)))

      (define (train-batch! examples)
        (for-each (lambda (e)
                    (unless (trm-example? e)
                      (error 'trm-train-batch! "not a trm-example" e))
                    (unless (= (length (trm-example-tokens e)) L)
                      (error 'trm-train-batch! "problem length differs from seq-len"
                             (length (trm-example-tokens e)) L)))
                  examples)
        (let-values (((y0 z0) (trm-initial-state model batch-size: (length examples))))
          (let loop ((s 1) (active examples) (y y0) (z z0) (records '()))
            (if (or (> s n-sup) (null? active))
                (reverse records)
                (let-values (((y-next z-next logits q history)
                              (trm-deep-recursion/history
                               model (trm-embed model (map trm-example-tokens active)) y z)))
                  (let-values (((loss stats) (supervision-loss active logits q history)))
                    (backward! loss)
                    (let*-values (((norm lr) (update!))
                                  ((halts) (map positive?
                                                (dtype-vector->list dtype (tensor-data q))))
                                  ((keep) (filter-map (lambda (h i) (and (not h) i))
                                                      halts (iota (length active)))))
                      (loop (+ s 1)
                            (filter-map (lambda (h e) (and (not h) e)) halts active)
                            (select-examples y-next keep)
                            (select-examples z-next keep)
                            (cons (append `((supervision-step . ,s)
                                            (active . ,(length active))
                                            (halted . ,(count identity halts)))
                                          stats
                                          `((grad-norm . ,norm)
                                            (learning-rate . ,lr)))
                                  records)))))))))

      (object
       ((trm-trainer? self) #t)
       ((trainer-model self) model)
       ((trainer-optimizer self) optimizer)
       ((trainer-ema self) ema)
       ((trainer-step self) step)
       ((trainer-settings self) settings)
       ((trainer-eval-vars self) eval-vars)
       ((trm-train-batch! self examples) (train-batch! examples)))))

  ;;; ==================================================================
  ;;; Evaluation
  ;;; ==================================================================

  (define (trm-evaluate model examples #!key (vars #f) (n-sup #f) (trace? #f))
    "Evaluates MODEL on the list of trm-example records EXAMPLES as one
     batch, with the variables VARS (default the model's own; pass
     (trainer-eval-vars trainer) for the EMA parameters).  Every problem
     runs all N-SUP supervision steps (default the configuration's
     N_sup), whatever its halting logit, and no gradient graph is built.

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
                            logit is positive, or #f
       step-exact-accuracy  exact accuracy after each step, in order
       trace                with TRACE? true, the predicted tokens after
                            each step: a list over steps of lists over
                            problems; otherwise #f"
    (let* ((config (trm-config model))
           (n-sup (or n-sup (trm-config-n-sup config)))
           (frozen (vars-map detach (or vars (trm-vars model))))
           (B (length examples))
           (x (trm-embed model (map trm-example-tokens examples) vars: frozen))
           (exact (lambda (predicted)
                    (map (lambda (e p)
                           (let-values (((c k all?) (score e p))) all?))
                         examples predicted))))
      (let-values (((y0 z0) (trm-initial-state model batch-size: B vars: frozen)))
        (let loop ((s 1) (y y0) (z z0)
                   (halt-steps (make-list B #f))
                   (halt-exact (make-list B #f))
                   (step-accuracy '())
                   (trace '())
                   (last-predicted #f))
          (if (> s n-sup)
              (let ((final-exact (exact last-predicted)))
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
                        (trace . ,(and trace? (reverse trace)))))))
              (let-values (((y z logits q) (trm-deep-recursion model x y z vars: frozen)))
                (let* ((predicted (predictions logits))
                       (exact-now (exact predicted))
                       (halting (map positive? (dtype-vector->list (tensor-dtype q)
                                                                   (tensor-data q))))
                       (first-halt? (map (lambda (h prev) (and h (not prev)))
                                         halting halt-steps)))
                  (loop (+ s 1) y z
                        (map (lambda (first? prev) (if first? s prev)) first-halt? halt-steps)
                        (map (lambda (first? prev now) (if first? now prev))
                             first-halt? halt-exact exact-now)
                        (cons (ratio (count identity exact-now) B) step-accuracy)
                        (if trace? (cons predicted trace) trace)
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
     the optimizer state and moments, and the trainer's settings and
     step count.  EXTRA is any further CBOR-serializable data to keep
     with them, such as a random seed or a position in the data."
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
         (optimizer . ((state . ,(optimizer-state optimizer))
                       (buffers . ,(optimizer-buffers optimizer))))
         (trainer . ((step . ,(trainer-step trainer))
                     (settings . ,(trainer-settings trainer))))
         (extra . ,extra)))))

  (define (copy-tensor-data! dst src)
    (let ((d (tensor-data dst))
          (s (tensor-data src)))
      (case (tensor-dtype dst)
        ((f32) (do ((i 0 (+ i 1))) ((= i (f32vector-length d)))
                 (f32vector-set! d i (f32vector-ref s i))))
        ((f64) (do ((i 0 (+ i 1))) ((= i (f64vector-length d)))
                 (f64vector-set! d i (f64vector-ref s i)))))))

  (define (load-trm-checkpoint filepath #!key (schedule #f))
    "Reads a checkpoint written by save-trm-checkpoint and returns two
     values: a trainer in the saved state, whose model is
     (trainer-model trainer), and the extra data.  A trainer that used
     its own learning-rate schedule needs it again as SCHEDULE."
    (let* ((ckpt (read-cbor-file filepath))
           (field (lambda (alist key)
                    (let ((entry (and (list? alist) (every pair? alist) (assq key alist))))
                      (and entry (cdr entry))))))
      (unless (eq? (field ckpt 'format) trm-checkpoint-format)
        (error 'load-trm-checkpoint "not a TRM checkpoint" filepath))
      (let ((version (field ckpt 'version)))
        (unless (and (fixnum? version) (<= 1 version trm-checkpoint-version))
          (error 'load-trm-checkpoint "unsupported checkpoint version" filepath version)))
      (let* ((config (alist->trm-config (field ckpt 'config)))
             (template (trm-vars (make-trm config rng: (make-rng 0))))
             (model (make-trm config vars: (serializable->vars (field ckpt 'variables)
                                                               template)))
             (trainer-data (field ckpt 'trainer))
             (settings (field trainer-data 'settings))
             (custom? (field settings 'custom-schedule)))
        (when (and custom? (not schedule))
          (error 'load-trm-checkpoint
                 "the checkpoint was trained with its own schedule; pass it as schedule:"))
        (let* ((keywords (append-map (lambda (entry)
                                       (if (eq? (car entry) 'custom-schedule)
                                           '()
                                           (list (string->keyword (symbol->string (car entry)))
                                                 (cdr entry))))
                                     settings))
               (trainer (apply make-trm-trainer model
                               initial-step: (field trainer-data 'step)
                               schedule: schedule
                               keywords))
               (optimizer-data (field ckpt 'optimizer)))
          (load-optimizer-state! (trainer-optimizer trainer)
                                 (field optimizer-data 'state)
                                 (field optimizer-data 'buffers))
          (let ((ema (trainer-ema trainer))
                (saved (field ckpt 'ema)))
            (when (and ema saved)
              (for-each copy-tensor-data!
                        (ema-get-params ema)
                        (tree-leaves
                         (vars-params
                          (serializable->vars saved
                                              (make-vars (vars-params (trm-vars model)) '())))))))
          (values trainer (or (field ckpt 'extra) '()))))))

) ;; end module

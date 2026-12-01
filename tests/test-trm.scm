;;;; test-trm.scm
;;;;
;;;; Tests for the Tiny Recursive Model (nanograd-trm): configuration,
;;;; variables, shapes, the parameter count, gradients through the last
;;;; latent recursion only, the detached path, determinism, the frozen
;;;; and live paths, for both the MLP-Mixer and the attention networks,
;;;; the residual scale with its calibration, and the recursion gain.

(import scheme
        (chicken base)
        (chicken blob)
        (chicken condition)
        (chicken format)
        (chicken random)
        (chicken string)
        (srfi 1)
        (srfi 4)
        test
        yasos
        nanograd-autograd
        nanograd-spec
        nanograd-gradient-detach
        nanograd-trm)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (set-random-seed! seed)
  (set-pseudo-random-seed! (string->blob (format #f "trm-test-seed-~A" seed))))

(define (assert-shape expected-shape tensor name)
  (test-assert name (equal? expected-shape (tensor-shape tensor))))

(define (data->list t)
  (case (tensor-dtype t)
    ((f32) (f32vector->list (tensor-data t)))
    ((f64) (f64vector->list (tensor-data t)))))

(define (same-data? a b)
  (equal? (data->list a) (data->list b)))

(define (grad->list t)
  "The gradient of T as a list, or #f when it has none."
  (let ((g (tensor-grad t)))
    (and g
         (case (tensor-dtype t)
           ((f32) (f32vector->list g))
           ((f64) (f64vector->list g))))))

(define (zero-or-no-grad? t)
  (let ((g (grad->list t)))
    (or (not g) (every zero? g))))

(define (nonzero-grad? t)
  (let ((g (grad->list t)))
    (and g (any (lambda (v) (not (zero? v))) g))))

(define (no-graph? tensor)
  "TENSOR does not require gradients and records no backward function."
  (and (not (tensor-requires-grad? tensor))
       (not (tensor-backward-fn tensor))
       (null? (tensor-children tensor))))

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

(define (count-scalars tensors)
  (fold + 0 (map (lambda (t) (apply * (tensor-shape t))) tensors)))

;; The test configuration: 5 token ids, 4 positions, D = 8, two blocks,
;; n = 2, T = 3, SwiGLU hidden sizes rounded up to a multiple of 8 (16
;; for token mixing, 24 for channel mixing), f64.
(define V 5)
(define L 4)
(define D 8)
(define tokens '(1 0 3 2))

(define (make-test-config network #!key (T 3))
  (make-trm-config V L hidden-dim: D n-layers: 2 n: 2 T: T n-sup: 2
                   network: network dtype: 'f64 n-heads: 2 multiple-of: 8))

(define (make-test-trm network #!key (T 3) (seed 7))
  (make-trm (make-test-config network T: T) rng: (make-rng seed)))

;; A constant weighting of the logits, so that the loss reaches every
;; output with a different weight.
(define logit-weights
  (make-base-tensor (list->f64vector (map (lambda (i) (- (* 0.1 (modulo i 7)) 0.3))
                                          (iota (* L V))))
                    (list L V) 'f64 #f))

(define (test-loss logits halt)
  "Weighted sum of the logits plus the halting logit."
  (add (sum-tensor (mul logits logit-weights)) (sum-tensor halt)))

(define (deep-recursion-loss trm)
  "Runs one deep recursion from the initial states and returns its loss
   and the detached states."
  (let ((x (trm-embed trm tokens)))
    (let-values (((y0 z0) (trm-initial-state trm)))
      (let-values (((y z logits halt) (trm-deep-recursion trm x y0 z0)))
        (values (test-loss logits halt) y z)))))

(define (last-cycle-loss trm)
  "The loss of a deep recursion computed by hand: T - 1 latent
   recursions on detached variables and inputs, then one on the live
   variables.  Its gradients are those of the last cycle alone."
  (let* ((T (trm-config-T (trm-config trm)))
         (frozen (vars-map detach (trm-vars trm)))
         (x (trm-embed trm tokens)))
    (let-values (((y0 z0) (trm-initial-state trm)))
      (let loop ((t 1) (y y0) (z z0))
        (if (< t T)
            (let-values (((y z) (trm-latent-recursion trm (detach x) (detach y) (detach z)
                                                      vars: frozen)))
              (loop (+ t 1) y z))
            (let-values (((y z) (trm-latent-recursion trm x y z)))
              (test-loss (trm-output-logits trm y) (trm-halt-logit trm y))))))))

(define (all-live-loss trm)
  "The loss after T latent recursions that all keep the graph."
  (let ((T (trm-config-T (trm-config trm)))
        (x (trm-embed trm tokens)))
    (let-values (((y0 z0) (trm-initial-state trm)))
      (let loop ((t 0) (y y0) (z z0))
        (if (< t T)
            (let-values (((y z) (trm-latent-recursion trm x y z)))
              (loop (+ t 1) y z))
            (test-loss (trm-output-logits trm y) (trm-halt-logit trm y)))))))

;;; ==================================================================
;;; Configuration
;;; ==================================================================

(test-group "Configuration"
  (let ((c (make-trm-config 10 36)))
    (test-assert "trm-config? of a configuration" (trm-config? c))
    (test "reference defaults"
          '((hidden-dim . 512) (n-layers . 2) (n . 6) (T . 3) (n-sup . 16)
            (network . mixer) (dtype . f32) (expansion . 4) (multiple-of . 256))
          (map (lambda (k) (assq k (trm-config->alist c)))
               '(hidden-dim n-layers n T n-sup network dtype expansion multiple-of)))
    (test "channel hidden size for D = 512 is 1536" 1536 (trm-channel-hidden-dim c))
    (test "token hidden size for L = 36 is 256" 256 (trm-token-hidden-dim c)))

  (let ((c (make-test-config 'mixer)))
    (test "accessors" (list V L D 2 2 3 2 'mixer 'f64 2)
          (list (trm-config-vocab-size c) (trm-config-seq-len c) (trm-config-hidden-dim c)
                (trm-config-n-layers c) (trm-config-n c) (trm-config-T c)
                (trm-config-n-sup c) (trm-config-network c) (trm-config-dtype c)
                (trm-config-n-heads c)))
    (test "token hidden size: round(4 * 4 * 2/3) = 11, up to 16" 16 (trm-token-hidden-dim c))
    (test "channel hidden size: round(4 * 8 * 2/3) = 21, up to 24" 24
          (trm-channel-hidden-dim c)))

  (test-assert "unknown network kind is an error"
               (raises? (lambda () (make-trm-config V L network: 'conv))))
  (test-assert "attention needs hidden-dim divisible by n-heads"
               (raises? (lambda () (make-trm-config V L hidden-dim: 10 n-heads: 4
                                                    network: 'attention))))
  (test-assert "make-trm rejects a non-configuration"
               (raises? (lambda () (make-trm '((vocab-size . 5)))))))

;;; ==================================================================
;;; Parameter count
;;; ==================================================================

(test-group "Parameter Count"
  ;; Mixer: embedding V D = 40; per block 3 L Ht + 3 D Hc = 192 + 576;
  ;; two blocks 1536; output head D V = 40; halting head D + 1 = 9.
  (test "mixer formula" 1625 (trm-parameter-count (make-test-config 'mixer)))
  ;; Attention: per block 4 D^2 + 3 D Hc = 256 + 576; two blocks 1664.
  (test "attention formula" 1753 (trm-parameter-count (make-test-config 'attention)))
  (for-each
   (lambda (network)
     (let ((trm (make-test-trm network)))
       (test (format #f "~A: parameters match the formula" network)
             (trm-parameter-count (trm-config trm))
             (count-scalars (parameters trm)))))
   '(mixer attention))
  (test "mixer: 16 parameter tensors" 16 (length (parameters (make-test-trm 'mixer))))
  (test "attention: 18 parameter tensors" 18
        (length (parameters (make-test-trm 'attention)))))

;;; ==================================================================
;;; Variables
;;; ==================================================================

(test-group "Variables"
  (let* ((trm (make-test-trm 'mixer))
         (vars (trm-vars trm))
         (paths (map car (tree-paths (vars-params vars)))))
    (test-assert "trm? of a model" (trm? trm))
    (test "first parameter is the embedding table" '(embedding table) (first paths))
    (test-assert "network blocks are named block0 and block1"
                 (and (member '(net block0 token-mix w1 weight) paths)
                      (member '(net block1 channel-mix w2 weight) paths)))
    (test-assert "no biases and no norm weights in the network"
                 (every (lambda (p) (not (or (memq 'bias p) (memq 'norm1 p) (memq 'norm2 p))))
                        (filter (lambda (p) (eq? (car p) 'net)) paths)))
    (test "heads come last" '((lm-head weight) (q-head weight) (q-head bias))
          (take-right paths 3))
    (test "halting weight starts at zero" (make-list D 0.0)
          (data->list (tree-ref (vars-params vars) '(q-head weight))))
    (test "halting bias starts at -5" '(-5.0)
          (data->list (tree-ref (vars-params vars) '(q-head bias))))
    (test "state holds the initial states" '((y-init) (z-init))
          (map car (tree-paths (vars-state vars))))
    (test-assert "initial states are not trainable"
                 (every (lambda (t) (not (tensor-requires-grad? t)))
                        (tree-leaves (vars-state vars))))
    (test-assert "initial states differ"
                 (not (same-data? (tree-ref (vars-state vars) '(y-init))
                                  (tree-ref (vars-state vars) '(z-init)))))
    (test "trm-network-spec is the net subtree's spec" 'net
          (spec-name (trm-network-spec trm)))))

;;; ==================================================================
;;; Shapes, for both networks
;;; ==================================================================

(for-each
 (lambda (network)
   (test-group (format #f "Shapes (~A)" network)
     (let* ((trm (make-test-trm network))
            (x (trm-embed trm tokens)))
       (assert-shape (list L D) x "embedded input is (L, D)")
       (test-assert "embedded input requires gradients" (tensor-requires-grad? x))
       (test-assert "a tensor of token ids embeds the same"
                    (same-data? x (trm-embed trm (make-base-tensor (list->f64vector
                                                                    (map exact->inexact tokens))
                                                                   (list L) 'f64 #f))))
       (test-assert "a wrong number of tokens is an error"
                    (raises? (lambda () (trm-embed trm '(1 2 3)))))
       (let-values (((y0 z0) (trm-initial-state trm)))
         (assert-shape (list L D) y0 "y_init is (L, D)")
         (assert-shape (list L D) z0 "z_init is (L, D)")
         (test-assert "initial states carry no graph" (and (no-graph? y0) (no-graph? z0)))
         (test-assert "y_init repeats one vector over the positions"
                      (let ((rows (chop (data->list y0) D)))
                        (every (lambda (r) (equal? r (car rows))) rows)))
         (let-values (((y z) (trm-latent-recursion trm x y0 z0)))
           (assert-shape (list L D) y "latent recursion y is (L, D)")
           (assert-shape (list L D) z "latent recursion z is (L, D)")
           (test-assert "latent recursion keeps the graph" (tensor-requires-grad? y))
           (test-assert "latent recursion changes y" (not (same-data? y y0))))
         (let-values (((y z logits halt) (trm-deep-recursion trm x y0 z0)))
           (assert-shape (list L D) y "deep recursion y is (L, D)")
           (assert-shape (list L D) z "deep recursion z is (L, D)")
           (test-assert "deep recursion returns detached states"
                        (and (no-graph? y) (no-graph? z)))
           (assert-shape (list L V) logits "logits are (L, V)")
           (assert-shape '(1) halt "halting logit is (1)")
           (test "a new model's halting logit is -5" '(-5.0) (data->list halt))
           (test-assert "logits require gradients" (tensor-requires-grad? logits))
           (let-values (((y2 z2 logits2 halt2) (trm-deep-recursion trm x y z)))
             (test-assert "a second deep recursion continues from the carried states"
                          (not (same-data? logits logits2)))))))))
 '(mixer attention))

;;; ==================================================================
;;; Embedding
;;; ==================================================================

(test-group "Embedding Scale"
  (let* ((trm (make-test-trm 'mixer))
         (table (tree-ref (vars-params (trm-vars trm)) '(embedding table)))
         (x (trm-embed trm tokens))
         (row (lambda (t i) (take (drop (data->list t) (* i D)) D))))
    (test-assert "each row is the table row times sqrt(D)"
                 (every (lambda (i tok)
                          (every (lambda (a b) (< (abs (- a (* (sqrt D) b))) 1e-12))
                                 (row x i) (row table tok)))
                        (iota L) tokens))))

;;; ==================================================================
;;; Gradients, for both networks
;;; ==================================================================

(for-each
 (lambda (network)
   (test-group (format #f "Gradient Through the Last Cycle Only (~A)" network)
     (let ((trm (make-test-trm network)))
       (zero-grad-layer! trm)
       (let-values (((loss y z) (deep-recursion-loss trm)))
         (backward! loss))
       (let ((deep-grads (map grad->list (parameters trm))))
         (test-assert "every parameter receives a gradient"
                      (every nonzero-grad? (parameters trm)))
         (zero-grad-layer! trm)
         (backward! (last-cycle-loss trm))
         (test-assert "gradients equal those of the last cycle alone"
                      (equal? deep-grads (map grad->list (parameters trm))))
         ;; All T cycles on the live variables give other gradients, so
         ;; the comparison above can tell the two apart.
         (zero-grad-layer! trm)
         (backward! (all-live-loss trm))
         (test-assert "gradients through every cycle differ"
                      (not (equal? deep-grads (map grad->list (parameters trm))))))))

   (test-group (format #f "Detached Cycles Leave No Gradient (~A)" network)
     ;; Initial states given as tensors that require gradients: the
     ;; detached cycles must not let any gradient reach them.
     (let* ((trm (make-test-trm network))
            (x (trm-embed trm tokens)))
       (let-values (((y-init z-init) (trm-initial-state trm)))
         (let ((y0 (make-base-tensor (tensor-data y-init) (list L D) 'f64 #t))
               (z0 (make-base-tensor (tensor-data z-init) (list L D) 'f64 #t)))
           (let-values (((y z logits halt) (trm-deep-recursion trm x y0 z0)))
             (backward! (test-loss logits halt)))
           (test-assert "no gradient on y_init" (zero-or-no-grad? y0))
           (test-assert "no gradient on z_init" (zero-or-no-grad? z0))
           (test-assert "stored initial states have no gradient"
                        (every zero-or-no-grad?
                               (tree-leaves (vars-state (trm-vars trm))))))))

     ;; With T = 1 there is no detached cycle, so the same states do
     ;; receive gradients: the check above can fail.
     (let* ((trm (make-test-trm network T: 1))
            (x (trm-embed trm tokens)))
       (let-values (((y-init z-init) (trm-initial-state trm)))
         (let ((y0 (make-base-tensor (tensor-data y-init) (list L D) 'f64 #t)))
           (let-values (((y z logits halt) (trm-deep-recursion trm x y0 z-init)))
             (backward! (test-loss logits halt)))
           (test-assert "with T = 1, y_init does receive a gradient" (nonzero-grad? y0)))))

     ;; The embedding gets the same gradient whether or not the detached
     ;; cycles ran on x: they used a detached copy of it.
     (let* ((trm (make-test-trm network))
            (table (tree-ref (vars-params (trm-vars trm)) '(embedding table))))
       (zero-grad-layer! trm)
       (let-values (((loss y z) (deep-recursion-loss trm)))
         (backward! loss))
       (let ((deep-grad (grad->list table)))
         (zero-grad-layer! trm)
         (backward! (last-cycle-loss trm))
         (test-assert "embedding gradient comes from the last cycle only"
                      (equal? deep-grad (grad->list table)))
         (test-assert "only the rows of the given tokens have gradients"
                      (let ((rows (chop deep-grad D)))
                        (every (lambda (i)
                                 (if (memv i tokens)
                                     (any (lambda (v) (not (zero? v))) (list-ref rows i))
                                     (every zero? (list-ref rows i))))
                               (iota V))))))))
 '(mixer attention))

;;; ==================================================================
;;; Frozen and live paths
;;; ==================================================================

(for-each
 (lambda (network)
   (test-group (format #f "Frozen and Live Paths (~A)" network)
     (let* ((trm (make-test-trm network))
            (frozen (vars-map detach (trm-vars trm)))
            (x (trm-embed trm tokens)))
       (let-values (((y0 z0) (trm-initial-state trm)))
         (let-values (((y-live z-live) (trm-latent-recursion trm x y0 z0))
                      ((y-frozen z-frozen) (trm-latent-recursion trm (detach x) y0 z0
                                                                 vars: frozen)))
           (test-assert "frozen y is bit-identical to live y" (same-data? y-live y-frozen))
           (test-assert "frozen z is bit-identical to live z" (same-data? z-live z-frozen))
           (test-assert "the frozen path builds no graph"
                        (and (no-graph? y-frozen) (no-graph? z-frozen)))
           (test-assert "frozen logits are bit-identical"
                        (same-data? (trm-output-logits trm y-live)
                                    (trm-output-logits trm y-frozen vars: frozen)))
           (test-assert "frozen halting logits are bit-identical"
                        (same-data? (trm-halt-logit trm y-live)
                                    (trm-halt-logit trm y-frozen vars: frozen))))
         (let-values (((y1 z1 logits1 halt1) (trm-deep-recursion trm x y0 z0))
                      ((y2 z2 logits2 halt2) (trm-deep-recursion trm (detach x) y0 z0
                                                                 vars: frozen)))
           (test-assert "a frozen deep recursion gives the same logits"
                        (same-data? logits1 logits2))
           (test-assert "a frozen deep recursion builds no graph" (no-graph? logits2)))))))
 '(mixer attention))

;;; ==================================================================
;;; Determinism and explicit variables
;;; ==================================================================

(define (deep-logits trm)
  (let ((x (trm-embed trm tokens)))
    (let-values (((y0 z0) (trm-initial-state trm)))
      (let-values (((y z logits halt) (trm-deep-recursion trm x y0 z0)))
        (data->list logits)))))

(test-group "Determinism"
  (let ((a (make-test-trm 'mixer seed: 11))
        (b (make-test-trm 'mixer seed: 11))
        (c (make-test-trm 'mixer seed: 12)))
    (test-assert "the same seed gives the same variables"
                 (every same-data?
                        (tree-leaves (vars-params (trm-vars a)))
                        (tree-leaves (vars-params (trm-vars b)))))
    (test-assert "the same seed gives the same initial states"
                 (every same-data?
                        (tree-leaves (vars-state (trm-vars a)))
                        (tree-leaves (vars-state (trm-vars b)))))
    (test "the same seed gives the same logits" (deep-logits a) (deep-logits b))
    (test-assert "a repeated run gives the same logits"
                 (equal? (deep-logits a) (deep-logits a)))
    (test-assert "another seed gives other logits"
                 (not (equal? (deep-logits a) (deep-logits c)))))

  (let ((config (make-test-config 'attention)))
    (set-random-seed! 3)
    (let ((a (make-trm config)))
      (set-random-seed! 3)
      (let ((b (make-trm config)))
        (test "the global generator with a fixed seed gives the same logits"
              (deep-logits a) (deep-logits b))))))

(test-group "Explicit Variables"
  (let* ((a (make-test-trm 'mixer seed: 21))
         (b (make-test-trm 'mixer seed: 22))
         (a-again (make-trm (trm-config a) vars: (trm-vars a))))
    (test "a model built on another's variables computes the same"
          (deep-logits a) (deep-logits a-again))
    (test-assert "it shares the parameter tensors"
                 (every eq? (parameters a) (parameters a-again)))
    (test-assert "computing with vars: uses those variables"
                 (equal? (deep-logits b)
                         (let ((x (trm-embed a tokens vars: (trm-vars b))))
                           (let-values (((y0 z0) (trm-initial-state a vars: (trm-vars b))))
                             (let-values (((y z logits halt)
                                           (trm-deep-recursion a x y0 z0 vars: (trm-vars b))))
                               (data->list logits))))))
    (test-assert "make-trm rejects a malformed variables tree"
                 (raises? (lambda () (make-trm (trm-config a) vars: '(1 2)))))))

;;; ==================================================================
;;; Configuration as an association list
;;; ==================================================================

(test-group "Configuration Round Trip"
  (let ((config (make-test-config 'attention)))
    (test "alist->trm-config inverts trm-config->alist"
          (trm-config->alist config)
          (trm-config->alist (alist->trm-config (trm-config->alist config))))
    (test "a missing residual scale is 1.0" 1.0
          (trm-config-residual-scale
           (alist->trm-config (alist-delete 'residual-scale (trm-config->alist config)))))
    (test-assert "a missing field is an error"
                 (raises? (lambda ()
                            (alist->trm-config (alist-delete 'n-sup
                                                             (trm-config->alist config))))))))

;;; ==================================================================
;;; Batches
;;; ==================================================================

(define other-tokens '(4 2 0 1))

(define (max-difference xs ys)
  (fold max 0.0 (map (lambda (a b) (abs (- a b))) xs ys)))

(define (single-run trm tokens)
  "Logits and halting logit of one deep recursion on one problem."
  (let ((x (trm-embed trm tokens)))
    (let-values (((y0 z0) (trm-initial-state trm)))
      (let-values (((y z logits halt) (trm-deep-recursion trm x y0 z0)))
        (values logits halt)))))

(for-each
 (lambda (network)
   (test-group (format #f "Batches (~A)" network)
     (let* ((trm (make-test-trm network seed: 31))
            (batch (list tokens other-tokens))
            (x (trm-embed trm batch)))
       (assert-shape (list 2 L D) x "embedded batch (2, L, D)")
       (test "embedding a batch = embedding each problem"
             (append (data->list (trm-embed trm tokens))
                     (data->list (trm-embed trm other-tokens)))
             (data->list x))
       (test-assert "a problem of the wrong length in a batch is an error"
                    (raises? (lambda () (trm-embed trm (list tokens '(1 2 3))))))
       (let-values (((y0 z0) (trm-initial-state trm batch-size: 2))
                    ((y1 z1) (trm-initial-state trm)))
         (assert-shape (list 2 L D) y0 "initial answer (2, L, D)")
         (test "every problem starts from y_init"
               (append (data->list y1) (data->list y1)) (data->list y0))
         (test "every problem starts from z_init"
               (append (data->list z1) (data->list z1)) (data->list z0))
         (let-values (((y z logits halt) (trm-deep-recursion trm x y0 z0))
                      ((logits-a halt-a) (single-run trm tokens))
                      ((logits-b halt-b) (single-run trm other-tokens)))
           (assert-shape (list 2 L V) logits "batch logits (2, L, V)")
           (assert-shape '(2) halt "batch halting logits (2)")
           (test-assert "batch logits = logits of each problem"
                        (< (max-difference (data->list logits)
                                           (append (data->list logits-a)
                                                   (data->list logits-b)))
                           1e-12))
           (test-assert "batch halting logits = halting logit of each problem"
                        (< (max-difference (data->list halt)
                                           (append (data->list halt-a) (data->list halt-b)))
                           1e-12)))
         (let-values (((y z logits halt history) (trm-deep-recursion/history trm x y0 z0))
                      ((y2 z2 logits2 halt2) (trm-deep-recursion trm x y0 z0)))
           (test "history: n latent states" 2 (length history))
           (test-assert "history states have the batch shape and gradients"
                        (every (lambda (h) (and (equal? (tensor-shape h) (list 2 L D))
                                                (tensor-requires-grad? h)))
                               history))
           (test-assert "the last history state is the returned z"
                        (same-data? (last history) z))
           (test-assert "the other values equal those of trm-deep-recursion"
                        (and (same-data? y y2) (same-data? z z2)
                             (same-data? logits logits2) (same-data? halt halt2))))
         ;; Gradients of a batch are the sums of the per-problem gradients.
         (let ((grads (lambda () (append-map grad->list (parameters trm))))
               (loss (lambda (logits halt)
                       (add (sum-tensor (mul logits logits)) (sum-tensor halt)))))
           (zero-grad-layer! trm)
           (let-values (((y z logits halt) (trm-deep-recursion trm x y0 z0)))
             (backward! (loss logits halt)))
           (let ((batch-grads (grads)))
             (zero-grad-layer! trm)
             (let-values (((logits halt) (single-run trm tokens)))
               (backward! (loss logits halt)))
             (let-values (((logits halt) (single-run trm other-tokens)))
               (backward! (loss logits halt)))
             (test-assert "batch gradients = sum of per-problem gradients"
                          (< (max-difference batch-grads (grads)) 1e-10))
             (zero-grad-layer! trm)))))))
 '(mixer attention))


;;; ==================================================================
;;; Residual scale
;;; ==================================================================

(define (scaled-config network scale)
  (make-trm-config V L hidden-dim: D n-layers: 2 n: 2 T: 3 n-sup: 2
                   network: network dtype: 'f64 n-heads: 2 multiple-of: 8
                   residual-scale: scale))

(define (named-params trm)
  (map (lambda (e) (cons (path->string (car e)) (data->list (cdr e))))
       (tree-paths (vars-params (trm-vars trm)))))

(define (output-projection? name)
  (and (substring-index "net/" name)
       (or (substring-index "/w2/" name) (substring-index "/wo/" name))))

(define problems '((1 0 3 2) (4 2 0 1) (0 0 2 3)))

(test-group "Residual Scale"
  (test "the default is the reference initialization" 1.0
        (trm-config-residual-scale (make-test-config 'mixer)))
  (test-assert "zero is an error" (raises? (lambda () (scaled-config 'mixer 0))))
  (test-assert "a negative scale is an error" (raises? (lambda () (scaled-config 'mixer -0.5))))
  (test-assert "another symbol is an error" (raises? (lambda () (scaled-config 'mixer 'fixed))))
  (for-each
   (lambda (network)
     (let ((plain (named-params (make-trm (scaled-config network 1.0) rng: (make-rng 3))))
           (scaled (named-params (make-trm (scaled-config network 0.25) rng: (make-rng 3)))))
       ;; Two per block: token and channel mixing, or attention and SwiGLU.
       (test (format #f "~A: two output projections per block" network)
             4
             (count (lambda (p) (output-projection? (car p))) plain))
       (test-assert (format #f "~A: output projections scaled" network)
                    (every (lambda (p q)
                             (or (not (output-projection? (car p)))
                                 (every (lambda (a b) (< (abs (- (* 0.25 a) b)) 1e-15))
                                        (cdr p) (cdr q))))
                           plain scaled))
       (test (format #f "~A: other parameters unchanged" network)
             (remove (lambda (p) (output-projection? (car p))) plain)
             (remove (lambda (p) (output-projection? (car p))) scaled))))
   '(mixer attention))
  (let* ((config (scaled-config 'mixer 0.5))
         (model (make-trm config rng: (make-rng 3)))
         (loaded (make-trm config vars: (trm-vars model))))
    (test "given variables are not scaled again" (named-params model) (named-params loaded))))

(test-group "Calibration"
  (let* ((auto (make-trm (scaled-config 'mixer 'auto) rng: (make-rng 3) calibration-target: 2.0))
         (scale (trm-config-residual-scale (trm-config auto)))
         (gain (lambda (trm) (last (trm-recursion-gain trm problems)))))
    (test-assert "the configuration holds the number found"
                 (and (real? scale) (< 0 scale 1)))
    (test-assert "two significant digits"
                 (< (abs (- (* scale 100) (round (* scale 100)))) 1e-9))
    (test "the same number and seed give the same model"
          (named-params auto)
          (named-params (make-trm (scaled-config 'mixer scale) rng: (make-rng 3))))
    (test-assert "the unscaled model amplifies more"
                 (> (gain (make-trm (scaled-config 'mixer 1.0) rng: (make-rng 3))) (gain auto)))
    (test "a target the unscaled model meets keeps 1.0" 1.0
          (trm-config-residual-scale
           (trm-config (make-trm (scaled-config 'mixer 'auto) rng: (make-rng 3)
                                 calibration-target: 1e6))))
    (test-assert "a higher target gives a larger scale"
                 (let ((higher (trm-config-residual-scale
                                (trm-config (make-trm (scaled-config 'mixer 'auto)
                                                      rng: (make-rng 3)
                                                      calibration-target: 20.0)))))
                   (and (< scale higher) (<= higher 1))))
    (test "last is the step N_sup"
          scale
          (trm-config-residual-scale
           (trm-config (make-trm (scaled-config 'mixer 'auto) rng: (make-rng 3)
                                 calibration-target: 2.0
                                 calibration-step: (trm-config-n-sup (scaled-config 'mixer 1.0))))))
    (test-assert "an unreachable target is an error"
                 (raises? (lambda () (make-trm (scaled-config 'mixer 'auto) rng: (make-rng 3)
                                               calibration-target: 1e-3))))
    (test "auto is kept when variables are given" 'auto
          (trm-config-residual-scale
           (trm-config (make-trm (scaled-config 'mixer 'auto) vars: (trm-vars auto)))))))

;;; ==================================================================
;;; Recursion gain
;;; ==================================================================

(test-group "Recursion Gain"
  (let* ((model (make-test-trm 'mixer))
         (gains (trm-recursion-gain model problems)))
    (test "one gain per supervision step" 2 (length gains))
    (test-assert "gains are positive" (every positive? gains))
    (test "the same seed gives the same gains" gains (trm-recursion-gain model problems))
    (test "the model's own variables are the default"
          gains (trm-recursion-gain model problems vars: (trm-vars model)))
    (test "steps as asked" 1 (length (trm-recursion-gain model problems n-sup: 1)))
    ;; In the linear regime the gain does not depend on the size of the change.
    (test-assert "independent of a small enough change"
                 (let ((a (car (trm-recursion-gain model problems eps: 1e-6 n-sup: 1)))
                       (b (car (trm-recursion-gain model problems eps: 1e-7 n-sup: 1))))
                   (< (abs (- a b)) (* 0.01 a))))
    (test-assert "no gradient graph on the parameters"
                 (every zero-or-no-grad? (parameters model)))))

(test-exit)

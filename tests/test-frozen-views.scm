;;;; test-frozen-views.scm
;;;;
;;;; Tests for frozen-views in nanograd-gradient-detach: a network written
;;;; as a function of an explicit parameter list, run through frozen
;;;; views of its parameters, builds no backward graph, gives the same
;;;; outputs as the live parameters and follows in-place optimizer updates.

(import scheme
        (chicken base)
        (chicken format)
        (chicken random)
        (chicken blob)
        (srfi 1)
        (srfi 4)
        test
        yasos
        nanograd-autograd
        nanograd-optimizer
        nanograd-gradient-detach)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (set-random-seed! seed)
  (set-pseudo-random-seed! (string->blob (number->string seed))))

(define (random-f64-tensor shape)
  (make-tensor64 (list->f64vector
                  (list-tabulate (apply * shape)
                                 (lambda (_) (- (pseudo-random-real) 0.5))))
                 shape))

(define (assert-shape expected-shape tensor name)
  (test-assert name (equal? expected-shape (tensor-shape tensor))))

(define (no-graph? tensor)
  "TENSOR does not require gradients and records no backward function."
  (and (not (tensor-requires-grad? tensor))
       (not (tensor-backward-fn tensor))
       (null? (tensor-children tensor))))

(define (grad-copy tensor)
  (let ((g (tensor-grad tensor)))
    (and g (f64vector->list g))))

(define (all-zero-grad? tensor)
  (every zero? (f64vector->list (tensor-grad tensor))))

;; Sequence length, model width and hidden width of the test network.
(define L 3)
(define D 4)
(define H 8)

(define (make-params)
  "Parameters (norm weight, W1, W2) of the test network."
  (list (make-tensor64 (make-f64vector D 1.0) (list D))
        (random-f64-tensor (list D H))
        (random-f64-tensor (list H D))))

(define (net params z)
  "Residual MLP block: z + silu(rmsnorm(z) W1) W2, for z of shape (L, D)."
  (let ((g (first params)) (w1 (second params)) (w2 (third params)))
    (add z (matmul-op (silu (matmul-op (rmsnorm z g) w1)) w2))))

;;; ==================================================================
;;; Tests
;;; ==================================================================

(test-group "Frozen Views Share Parameter Data"
  (set-random-seed! 1)
  (let* ((params (make-params))
         (frozen (frozen-views params)))
    (test "one view per parameter" (length params) (length frozen))
    (test-assert "views share the data vectors"
                 (every (lambda (p v) (eq? (tensor-data p) (tensor-data v))) params frozen))
    (test-assert "views keep shape and dtype"
                 (every (lambda (p v) (and (equal? (tensor-shape p) (tensor-shape v))
                                           (eq? (tensor-dtype p) (tensor-dtype v))))
                        params frozen))
    (test-assert "views do not require gradients"
                 (not (any tensor-requires-grad? frozen)))
    (test-assert "views have no gradient buffers"
                 (not (any tensor-grad frozen)))))

(test-group "Forward Through Frozen Views Builds No Graph"
  (set-random-seed! 2)
  (let* ((params (make-params))
         (frozen (frozen-views params))
         (z (detach (random-f64-tensor (list L D))))
         (out (net frozen z)))
    (assert-shape (list L D) out "output shape is (L, D)")
    (test-assert "output has no backward function and no children" (no-graph? out))
    (test-assert "parameter gradients stay zero"
                 (every all-zero-grad? params))))

(test-group "Frozen and Live Outputs Are Identical"
  (set-random-seed! 3)
  (let* ((params (make-params))
         (frozen (frozen-views params))
         (z (detach (random-f64-tensor (list L D))))
         (live-out (net params z))
         (frozen-out (net frozen z)))
    (test-assert "live output requires gradients" (tensor-requires-grad? live-out))
    (test "bit-identical outputs"
          (f64vector->list (tensor-data live-out))
          (f64vector->list (tensor-data frozen-out)))))

(test-group "Frozen Views Follow Optimizer Updates"
  (set-random-seed! 4)
  (let* ((params (make-params))
         (frozen (frozen-views params))
         (opt (make-adamw params learning-rate: 0.01 weight-decay: 0.1))
         (z (detach (random-f64-tensor (list L D))))
         (before (f64vector->list (tensor-data (net frozen z)))))
    (backward! (sum-tensor (net params z)))
    (step! opt)
    (let ((after-frozen (f64vector->list (tensor-data (net frozen z))))
          (after-live (f64vector->list (tensor-data (net params z)))))
      (test-assert "the update changed the output" (not (equal? before after-frozen)))
      (test "frozen output matches the updated live output" after-live after-frozen)
      (test-assert "views still share the data vectors"
                   (every (lambda (p v) (eq? (tensor-data p) (tensor-data v)))
                          params frozen)))))

(test-group "Deep Recursion: Gradient Only Through the Last Cycle"
  ;; T - 1 cycles through the frozen views, then one live cycle, as in a
  ;; TRM deep recursion.  The parameter gradients must equal those of the
  ;; live cycle alone, started from the same state.
  (set-random-seed! 5)
  (let* ((params (make-params))
         (frozen (frozen-views params))
         (z0 (random-f64-tensor (list L D)))
         (z-frozen (net frozen (net frozen (detach z0))))
         (out (net params z-frozen)))
    (test-assert "state after frozen cycles has no graph" (no-graph? z-frozen))
    (backward! (sum-tensor out))
    (let ((grads (map grad-copy params)))
      (test-assert "every parameter receives a gradient"
                   (every (lambda (p) (not (all-zero-grad? p))) params))
      (test-assert "initial state receives no gradient" (all-zero-grad? z0))
      (for-each zero-grad! params)
      (backward! (sum-tensor (net params (detach z-frozen))))
      (test "gradients equal those of the last cycle alone"
            grads (map grad-copy params)))))

(test-group "Inputs That Require Gradients Still Build a Graph"
  ;; Frozen parameters remove the parameters from the graph, not the
  ;; inputs; a detached cycle must also detach its inputs.
  (set-random-seed! 6)
  (let* ((frozen (frozen-views (make-params)))
         (x (random-f64-tensor (list L D)))
         (with-live-input (net frozen x))
         (with-detached-input (net frozen (detach x))))
    (test-assert "live input: output requires gradients"
                 (tensor-requires-grad? with-live-input))
    (test-assert "detached input: output has no graph"
                 (no-graph? with-detached-input))
    (backward! (sum-tensor with-live-input))
    (test-assert "live input receives a gradient" (not (all-zero-grad? x)))))

(test-exit)

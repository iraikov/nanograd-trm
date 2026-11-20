;;;; test-self-supervised-loss.scm
;;;;
;;;; Test suite for the self-supervised loss functions of
;;;; nanograd-self-supervised-losses: values, gradients and edge cases.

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
        nanograd-self-supervised-losses)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (set-random-seed! seed)
  (set-pseudo-random-seed! (string->blob (number->string seed))))

(define (approx-equal? actual expected tolerance)
  (<= (abs (- actual expected)) tolerance))

(define-syntax test-approximate
  (syntax-rules ()
    ((test-approximate name expected actual tolerance)
     (test-assert name (approx-equal? actual expected tolerance)))))

(define tol 1e-6)

(define (tensor-elt tensor i)
  "Element I of the data vector of TENSOR."
  (case (tensor-dtype tensor)
    ((f32) (f32vector-ref (tensor-data tensor) i))
    ((f64) (f64vector-ref (tensor-data tensor) i))))

(define (scalar-value tensor)
  (tensor-elt tensor 0))

(define (grad-elt tensor i)
  (case (tensor-dtype tensor)
    ((f32) (f32vector-ref (tensor-grad tensor) i))
    ((f64) (f64vector-ref (tensor-grad tensor) i))))

(define (scalar32 v)
  (make-tensor32 (f32vector v) '(1)))

(define (make-simple-z-history n)
  "z-history [0, 1, ..., n-1] of shape-(1) tensors."
  (map (lambda (i) (scalar32 (exact->inexact i))) (iota n)))

(define (make-constant-z-history n value)
  (make-list n (scalar32 value)))

(define (make-simple-predictor)
  "Predictor z_next = z_curr + 1."
  (lambda (z) (add z (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))))

(define (make-constant-net value)
  (lambda (z) (make-tensor32 (f32vector value) '(1) requires-grad?: #f)))

(define (make-simple-decoder output-dim)
  (lambda (z)
    (make-tensor32 (make-f32vector output-dim 1.0) (list output-dim)
                   requires-grad?: #f)))

(define (random-f64-tensor n)
  (make-tensor64 (list->f64vector
                  (list-tabulate n (lambda (_) (- (* 2.0 (pseudo-random-real)) 1.0))))
                 (list n)))

(define (numerical-gradient loss-thunk tensor i #!key (h 1e-6))
  "Central finite difference of the scalar LOSS-THUNK with respect to
   element I of the f64 TENSOR."
  (let* ((data (tensor-data tensor))
         (x0 (f64vector-ref data i)))
    (f64vector-set! data i (+ x0 h))
    (let ((lp (scalar-value (loss-thunk))))
      (f64vector-set! data i (- x0 h))
      (let ((lm (scalar-value (loss-thunk))))
        (f64vector-set! data i x0)
        (/ (- lp lm) (* 2.0 h))))))

(define (gradient-matches? loss-thunk tensors #!key (tolerance 1e-6))
  "Run backward on (LOSS-THUNK) and compare every element of the
   gradients of TENSORS with central finite differences."
  (for-each zero-grad! tensors)
  (backward! (loss-thunk))
  (every (lambda (t)
           (every (lambda (i)
                    (approx-equal? (grad-elt t i)
                                   (numerical-gradient loss-thunk t i)
                                   tolerance))
                  (iota (apply * (tensor-shape t)))))
         tensors))

(define (gradient-all-zero? tensor)
  (every (lambda (i) (= 0.0 (grad-elt tensor i)))
         (iota (apply * (tensor-shape tensor)))))

;;; ==================================================================
;;; Consistency Loss
;;; ==================================================================

(test-group "Consistency Loss"

  (test-group "Empty or single-element history gives zero loss"
    (test-approximate "empty history" 0.0
                      (scalar-value (consistency-loss '())) tol)
    (test-approximate "single state" 0.0
                      (scalar-value (consistency-loss (list (scalar32 1.0)))) tol))

  (test-group "Identical states give zero loss"
    (test-approximate "five equal states" 0.0
                      (scalar-value (consistency-loss (make-constant-z-history 5 2.0)))
                      tol))

  (test-group "Linear progression"
    ;; z = [0, 1, 2]: (1-0)^2 + (2-1)^2 = 2
    (test-approximate "loss is 2" 2.0
                      (scalar-value (consistency-loss (make-simple-z-history 3)))
                      tol))

  (test-group "Large jump"
    ;; (10-0)^2 = 100
    (test-approximate "loss is 100" 100.0
                      (scalar-value (consistency-loss (list (scalar32 0.0)
                                                            (scalar32 10.0))))
                      tol))

  (test-group "Weighted consistency"
    ;; step 0->1: 1.0 * 1, step 1->2: 2.0 * 1, total 3
    (let ((weight-fn (lambda (i n) (if (> i 0) 2.0 1.0))))
      (test-approximate "loss is 3" 3.0
                        (scalar-value (weighted-consistency-loss
                                       (make-simple-z-history 3)
                                       weight-fn: weight-fn))
                        tol)))

  (test-group "Multi-dimensional z-states"
    ;; mean((2-1)^2, (3-2)^2) = 1
    (let ((z1 (make-tensor32 (f32vector 1.0 2.0) '(2)))
          (z2 (make-tensor32 (f32vector 2.0 3.0) '(2))))
      (test-approximate "loss is the mean squared difference" 1.0
                        (scalar-value (consistency-loss (list z1 z2)))
                        tol)))

  (test-group "Result dtype follows the inputs"
    (let ((z1 (make-tensor64 (f64vector 0.0) '(1)))
          (z2 (make-tensor64 (f64vector 1.0) '(1))))
      (test "f64 inputs give an f64 loss" 'f64
            (tensor-dtype (consistency-loss (list z1 z2)))))))

;;; ==================================================================
;;; Reconstruction Loss
;;; ==================================================================

(test-group "Reconstruction Loss"

  (test-group "Perfect reconstruction"
    (let* ((x (make-tensor32 (f32vector 1.0 2.0 3.0) '(3)))
           (z (scalar32 5.0)))
      (test-approximate "loss is 0" 0.0
                        (scalar-value (reconstruction-loss z x (lambda (z) x)))
                        tol)))

  (test-group "Imperfect reconstruction"
    ;; mean of squared differences [1, 1, 1] = 1
    (let* ((x (make-tensor32 (f32vector 1.0 2.0 3.0) '(3)))
           (z (scalar32 5.0))
           (decoder (lambda (z) (make-tensor32 (f32vector 2.0 3.0 4.0) '(3)))))
      (test-approximate "loss is 1" 1.0
                        (scalar-value (reconstruction-loss z x decoder))
                        tol)))

  (test-group "Decoder receives z"
    (let* ((x (scalar32 1.0))
           (z (scalar32 42.0))
           (seen #f)
           (decoder (lambda (z-in) (set! seen (scalar-value z-in)) x)))
      (reconstruction-loss z x decoder)
      (test-approximate "decoder input is z" 42.0 seen tol))))

;;; ==================================================================
;;; Predictive Loss
;;; ==================================================================

(test-group "Predictive Loss"

  (test-group "Empty or single-element history gives zero loss"
    (let ((predictor (lambda (z) z)))
      (test-approximate "empty history" 0.0
                        (scalar-value (predictive-loss '() predictor)) tol)
      (test-approximate "single state" 0.0
                        (scalar-value (predictive-loss (list (scalar32 1.0)) predictor))
                        tol)))

  (test-group "Perfect prediction"
    (test-approximate "loss is 0" 0.0
                      (scalar-value (predictive-loss (make-simple-z-history 3)
                                                     (make-simple-predictor)))
                      tol))

  (test-group "Imperfect prediction"
    ;; predict 0 for 1 and 2: 1 + 4 = 5
    (test-approximate "loss is 5" 5.0
                      (scalar-value (predictive-loss (make-simple-z-history 3)
                                                     (make-constant-net 0.0)))
                      tol))

  (test-group "Longer sequence"
    (test-approximate "loss is 0" 0.0
                      (scalar-value (predictive-loss (make-simple-z-history 10)
                                                     (make-simple-predictor)))
                      tol)))

;;; ==================================================================
;;; Contrastive Loss
;;; ==================================================================

(test-group "Contrastive Loss"

  (test-group "Identical states"
    ;; distance 0, violation 2, squared 4
    (test-approximate "loss is margin squared" 4.0
                      (scalar-value (contrastive-z-loss (scalar32 1.0) (scalar32 1.0) 2.0))
                      1e-5))

  (test-group "Well-separated states"
    (test-approximate "loss is 0" 0.0
                      (scalar-value (contrastive-z-loss (scalar32 0.0) (scalar32 10.0) 2.0))
                      tol))

  (test-group "Margin violation"
    ;; distance 1, violation 1, squared 1
    (test-approximate "loss is 1" 1.0
                      (scalar-value (contrastive-z-loss (scalar32 0.0) (scalar32 1.0) 2.0))
                      tol))

  (test-group "Linear and squared hinge"
    ;; violation 3 - 1 = 2
    (let ((zc (scalar32 0.0))
          (zi (scalar32 1.0)))
      (test-approximate "squared hinge is 4" 4.0
                        (scalar-value (contrastive-z-loss zc zi 3.0 use-squared?: #t))
                        tol)
      (test-approximate "linear hinge is 2" 2.0
                        (scalar-value (contrastive-z-loss zc zi 3.0 use-squared?: #f))
                        tol))))

;;; ==================================================================
;;; Information Bottleneck Loss
;;; ==================================================================

(test-group "Information Bottleneck Loss"

  (test-group "Zero vector"
    (test-approximate "variance loss is 0" 0.0
                      (scalar-value (information-bottleneck-loss
                                     (make-tensor32 (f32vector 0.0 0.0 0.0) '(3)) 0.1))
                      tol))

  (test-group "Constant vector"
    (test-approximate "variance loss is 0" 0.0
                      (scalar-value (information-bottleneck-loss
                                     (make-tensor32 (f32vector 5.0 5.0 5.0) '(3)) 0.1))
                      tol))

  (test-group "Variable vector"
    ;; [0, 1, 2]: variance 2/3, times beta 0.1
    (test-approximate "variance loss is beta * 2/3" (/ 0.2 3.0)
                      (scalar-value (information-bottleneck-loss
                                     (make-tensor32 (f32vector 0.0 1.0 2.0) '(3)) 0.1))
                      tol))

  (test-group "L2 norm bottleneck"
    ;; 0.1 * (9 + 16)
    (test-approximate "loss is 2.5" 2.5
                      (scalar-value (information-bottleneck-loss
                                     (make-tensor32 (f32vector 3.0 4.0) '(2)) 0.1
                                     use-variance?: #f))
                      tol))

  (test-group "Beta scaling"
    (let ((z (make-tensor32 (f32vector 1.0 2.0) '(2))))
      (test-approximate "beta 0.5 is five times beta 0.1"
                        (* 5.0 (scalar-value (information-bottleneck-loss
                                              z 0.1 use-variance?: #f)))
                        (scalar-value (information-bottleneck-loss
                                       z 0.5 use-variance?: #f))
                        tol))))

;;; ==================================================================
;;; Diversity Loss
;;; ==================================================================

(test-group "Diversity Loss"

  (test-group "Empty or single-element history gives zero loss"
    (test-approximate "empty history" 0.0
                      (scalar-value (diversity-loss '())) tol)
    (test-approximate "single state" 0.0
                      (scalar-value (diversity-loss (list (scalar32 1.0)))) tol))

  (test-group "Well-separated states"
    (test-approximate "loss is 0" 0.0
                      (scalar-value (diversity-loss (list (scalar32 0.0) (scalar32 10.0))
                                                    min-distance: 2.0))
                      tol))

  (test-group "Too-similar states"
    ;; 2.0 - 0.5
    (test-approximate "loss is 1.5" 1.5
                      (scalar-value (diversity-loss (list (scalar32 0.0) (scalar32 0.5))
                                                    min-distance: 2.0))
                      tol))

  (test-group "Multiple pairs contribute"
    ;; pairs: 1.5 + 1.0 + 1.5
    (test-approximate "loss is 4" 4.0
                      (scalar-value (diversity-loss (list (scalar32 0.0)
                                                          (scalar32 0.5)
                                                          (scalar32 1.0))
                                                    min-distance: 2.0))
                      tol)))

;;; ==================================================================
;;; Smoothness Loss
;;; ==================================================================

(test-group "Smoothness Loss"

  (test-group "Fewer than three states gives zero loss"
    (test-approximate "empty history" 0.0
                      (scalar-value (smoothness-loss '())) tol)
    (test-approximate "one state" 0.0
                      (scalar-value (smoothness-loss (list (scalar32 1.0)))) tol)
    (test-approximate "two states" 0.0
                      (scalar-value (smoothness-loss (list (scalar32 1.0) (scalar32 2.0))))
                      tol))

  (test-group "Linear progression"
    (test-approximate "loss is 0" 0.0
                      (scalar-value (smoothness-loss (make-simple-z-history 5))) tol))

  (test-group "Constant sequence"
    (test-approximate "loss is 0" 0.0
                      (scalar-value (smoothness-loss (make-constant-z-history 5 3.0)))
                      tol))

  (test-group "Oscillating sequence"
    ;; second difference 0 - 2*5 + 0 = -10, squared 100
    (test-approximate "loss is 100" 100.0
                      (scalar-value (smoothness-loss (list (scalar32 0.0)
                                                           (scalar32 5.0)
                                                           (scalar32 0.0))))
                      tol)))

;;; ==================================================================
;;; Combined Self-Supervised Loss
;;; ==================================================================

(test-group "Combined Self-Supervised Loss"

  (test-group "Consistency only matches the standalone loss"
    (let* ((z-history (make-simple-z-history 3))
           (z-final (last z-history))
           (x (scalar32 1.0)))
      (let-values (((loss components)
                    (combined-self-supervised-loss z-history z-final x
                                                   lambda-consistency: 1.0)))
        (test-approximate "total equals consistency loss"
                          (scalar-value (consistency-loss z-history))
                          (scalar-value loss) tol)
        (test-assert "consistency component present" (assoc 'consistency components))
        (test-assert "total component present" (assoc 'total components)))))

  (test-group "Consistency and reconstruction combine"
    ;; consistency 2; reconstruction of x = 1 from decoder output 1 is 0
    (let* ((z-history (make-simple-z-history 3))
           (z-final (last z-history))
           (x (scalar32 3.0)))
      (let-values (((loss components)
                    (combined-self-supervised-loss z-history z-final x
                                                   decoder-net: (make-simple-decoder 1)
                                                   lambda-consistency: 1.0
                                                   lambda-reconstruction: 0.5)))
        (test-approximate "consistency component is 2" 2.0
                          (scalar-value (cdr (assoc 'consistency components))) tol)
        ;; 0.5 * (1 - 3)^2
        (test-approximate "reconstruction component is 2" 2.0
                          (scalar-value (cdr (assoc 'reconstruction components))) tol)
        (test-approximate "total is the sum" 4.0 (scalar-value loss) tol))))

  (test-group "Zero weights"
    (let* ((z-history (make-simple-z-history 3))
           (z-final (last z-history))
           (x (scalar32 1.0)))
      (let-values (((loss components)
                    (combined-self-supervised-loss z-history z-final x
                                                   lambda-consistency: 0.0)))
        (test-approximate "total is 0" 0.0 (scalar-value loss) tol))))

  (test-group "Components returned in an alist"
    (let* ((z-history (make-simple-z-history 3))
           (z-final (last z-history))
           (x (scalar32 1.0)))
      (let-values (((loss components)
                    (combined-self-supervised-loss z-history z-final x)))
        (for-each (lambda (key)
                    (test-assert (sprintf "~A component present" key)
                                 (assoc key components)))
                  '(consistency reconstruction predictive bottleneck
                    diversity smoothness total))))))

;;; ==================================================================
;;; Gradient Flow
;;; ==================================================================

(test-group "Gradient Flow"

  (test-group "Consistency loss"
    (let* ((z1 (scalar32 0.0))
           (z2 (add z1 (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f)))
           (loss (consistency-loss (list z1 z2))))
      (test-assert "loss requires grad" (tensor-requires-grad? loss))
      (backward! loss)
      ;; z2 - z1 is the constant 1, so the gradient on z1 cancels
      (test-approximate "gradient on z1 is 0" 0.0 (grad-elt z1 0) tol)))

  (test-group "Combined loss"
    (let* ((z1 (scalar32 0.0))
           (z2 (scalar32 2.0)))
      (let-values (((loss components)
                    (combined-self-supervised-loss (list z1 z2) z2 (scalar32 1.0)
                                                   lambda-consistency: 1.0)))
        (backward! loss)
        ;; d/dz1 (z2 - z1)^2 = -2 (z2 - z1) = -4
        (test-approximate "gradient on z1 is -4" -4.0 (grad-elt z1 0) tol)
        (test-approximate "gradient on z2 is 4" 4.0 (grad-elt z2 0) tol)))))

;;; ==================================================================
;;; Gradient Correctness
;;; ==================================================================

(test-group "Gradient Correctness"

  (test-group "Contrastive loss matches finite differences"
    (set-random-seed! 42)
    (let ((a (random-f64-tensor 4))
          (b (random-f64-tensor 4)))
      (test-assert "squared hinge gradient"
                   (gradient-matches? (lambda () (contrastive-z-loss a b 5.0)) (list a b)))
      (test-assert "linear hinge gradient"
                   (gradient-matches? (lambda () (contrastive-z-loss a b 5.0
                                                                     use-squared?: #f))
                                      (list a b)))
      (zero-grad! a)
      (backward! (contrastive-z-loss a b 5.0))
      (test-assert "gradient is non-zero inside the margin"
                   (not (gradient-all-zero? a)))))

  (test-group "Contrastive loss is flat beyond the margin"
    (let ((a (make-tensor64 (f64vector 0.0 0.0) '(2)))
          (b (make-tensor64 (f64vector 3.0 4.0) '(2))))
      (backward! (contrastive-z-loss a b 1.0))
      (test-assert "gradient on a is zero" (gradient-all-zero? a))
      (test-assert "gradient on b is zero" (gradient-all-zero? b))))

  (test-group "Diversity loss matches finite differences"
    (set-random-seed! 7)
    (let ((z1 (random-f64-tensor 3))
          (z2 (random-f64-tensor 3))
          (z3 (random-f64-tensor 3)))
      (test-assert "pairwise hinge gradient"
                   (gradient-matches? (lambda ()
                                        (diversity-loss (list z1 z2 z3) min-distance: 10.0))
                                      (list z1 z2 z3)))
      (test-assert "gradient is non-zero" (not (gradient-all-zero? z1)))))

  (test-group "Diversity loss of identical states has a finite gradient"
    (let ((z1 (make-tensor64 (f64vector 1.0 1.0) '(2)))
          (z2 (make-tensor64 (f64vector 1.0 1.0) '(2))))
      (backward! (diversity-loss (list z1 z2) min-distance: 1.0))
      (test-assert "gradient has no NaN"
                   (every (lambda (i) (not (nan? (grad-elt z1 i)))) '(0 1)))))

  (test-group "Information bottleneck variance gradient"
    ;; d/dz_i beta (1/n) sum (z_j - m)^2 = beta * 2 (z_i - m) / n
    (let* ((beta 0.1)
           (z (make-tensor64 (f64vector 0.0 1.0 2.0 5.0) '(4)))
           (m 2.0))
      (backward! (information-bottleneck-loss z beta))
      (test-assert "gradient equals 2 beta (z_i - m) / n"
                   (every (lambda (i)
                            (approx-equal? (grad-elt z i)
                                           (/ (* 2.0 beta (- (tensor-elt z i) m)) 4.0)
                                           1e-12))
                          (iota 4)))
      (test-assert "matches finite differences"
                   (gradient-matches? (lambda () (information-bottleneck-loss z beta))
                                      (list z)))))

  (test-group "Smoothness and predictive losses match finite differences"
    (set-random-seed! 3)
    (let ((z1 (random-f64-tensor 2))
          (z2 (random-f64-tensor 2))
          (z3 (random-f64-tensor 2)))
      (test-assert "smoothness gradient"
                   (gradient-matches? (lambda () (smoothness-loss (list z1 z2 z3)))
                                      (list z1 z2 z3)))
      (test-assert "predictive gradient"
                   (gradient-matches? (lambda ()
                                        (predictive-loss (list z1 z2 z3)
                                                         (lambda (z) (scale-op z 0.5))))
                                      (list z1 z2 z3))))))

(test-exit)

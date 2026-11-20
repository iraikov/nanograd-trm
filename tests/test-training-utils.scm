;; Comprehensive Test Suite for Training Utilities Module
;; Tests learning rate schedules and gradient clipping

(import scheme)
(import (chicken base))
(import (chicken format))
(import (srfi 1))
(import (srfi 4))
(import test)
(import yasos)
(import nanograd-autograd)
(import nanograd-layer)
(import nanograd-training)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

;; Each test case procedure chains its assertions with `and', so the
;; assertion helpers return the outcome of the check.

(define (approx-equal? actual expected tolerance)
  (<= (abs (- actual expected)) tolerance))

(define (assert-true condition msg)
  (test-assert msg condition)
  (and condition #t))

(define (assert-approx actual expected msg #!optional (eps 1e-5))
  (let ((ok (approx-equal? actual expected eps)))
    (test-assert (format #f "~A (expected ~A, got ~A)" msg expected actual) ok)
    ok))

(define (get-tensor-value tensor)
  "Extract scalar value from single-element tensor."
  (let ((data (tensor-data tensor))
        (dtype (tensor-dtype tensor)))
    (case dtype
      ((f32) (f32vector-ref data 0))
      ((f64) (f64vector-ref data 0))
      (else (error "Unsupported dtype")))))

;;; ==================================================================
;;; Learning Rate Schedule Tests
;;; ==================================================================

(define (test-constant-schedule)
  "Test constant learning rate schedule."
  (let ((schedule (make-constant-schedule 0.001)))
    (and (assert-approx (schedule 0) 0.001 "Step 0")
         (assert-approx (schedule 100) 0.001 "Step 100")
         (assert-approx (schedule 10000) 0.001 "Step 10000"))))

(define (test-linear-warmup)
  "Test linear warmup schedule."
  (let ((schedule (make-linear-warmup-schedule 0.0 1e-3 1000)))
    (and (assert-approx (schedule 0) 0.0 "Start at 0")
         (assert-approx (schedule 500) 5e-4 "Halfway point" 1e-6)
         (assert-approx (schedule 1000) 1e-3 "End at target")
         (assert-approx (schedule 2000) 1e-3 "Stay at target after warmup"))))

(define (test-cosine-schedule-no-warmup)
  "Test cosine schedule without warmup."
  (let ((schedule (make-cosine-schedule 1e-3 1e-6 1000)))
    (and (assert-approx (schedule 0) 1e-3 "Start at max-lr" 1e-6)
         (assert-true (< (schedule 500) 1e-3) "Middle lower than max")
         (assert-true (> (schedule 500) 1e-6) "Middle higher than min")
         (assert-approx (schedule 1000) 1e-6 "End at min-lr" 1e-6))))

(define (test-cosine-schedule-with-warmup)
  "Test cosine schedule with warmup."
  (let ((schedule (make-cosine-schedule 1e-3 1e-6 1000 warmup-steps: 100)))
    (and (assert-approx (schedule 0) 0.0 "Warmup starts at 0" 1e-6)
         (assert-approx (schedule 50) 5e-4 "Warmup halfway" 1e-5)
         (assert-approx (schedule 100) 1e-3 "Warmup complete" 1e-6)
         (assert-true (< (schedule 500) 1e-3) "Cosine decay active")
         (assert-approx (schedule 1000) 1e-6 "End at min-lr" 1e-6))))

(define (test-cosine-warmup-wrapper)
  "Test convenience wrapper for cosine with warmup."
  (let ((schedule (make-cosine-warmup-schedule 1e-4 1e-6 60000 2000)))
    (and (assert-approx (schedule 0) 0.0 "Start at 0" 1e-6)
         (assert-approx (schedule 2000) 1e-4 "After warmup at max" 1e-6)
         (assert-true (< (schedule 30000) 1e-4) "Midpoint decayed")
         (assert-approx (schedule 60000) 1e-6 "End at min" 1e-6))))

(define (test-step-decay)
  "Test step decay schedule."
  (let ((schedule (make-step-decay-schedule 1e-3 0.1 1000)))
    (and (assert-approx (schedule 0) 1e-3 "Initial LR")
         (assert-approx (schedule 999) 1e-3 "Before first decay")
         (assert-approx (schedule 1000) 1e-4 "After first decay" 1e-6)
         (assert-approx (schedule 2000) 1e-5 "After second decay" 1e-6)
         (assert-approx (schedule 3000) 1e-6 "After third decay" 1e-6))))

(define (test-step-decay-with-warmup)
  "Test step decay with warmup."
  (let ((schedule (make-step-decay-schedule 1e-3 0.1 1000 warmup-steps: 100)))
    (and (assert-approx (schedule 0) 0.0 "Warmup start" 1e-6)
         (assert-approx (schedule 100) 1e-3 "Warmup end")
         (assert-approx (schedule 1100) 1e-4 "After first decay" 1e-6))))

;;; ==================================================================
;;; Gradient Clipping Tests
;;; ==================================================================

(define (test-gradient-norm-computation)
  "Test computing global gradient norm."
  (let* ((p1 (make-tensor32 (f32vector 0.0 0.0) '(2)))
         (p2 (make-tensor32 (f32vector 0.0 0.0 0.0) '(3)))
         ;; Set gradients: p1=[3,4], p2=[0,0,0]
         (g1 (f32vector 3.0 4.0))
         (g2 (f32vector 0.0 0.0 0.0)))
    
    (set-grad! p1 g1)
    (set-grad! p2 g2)
    
    ;; Norm = sqrt(3^2 + 4^2) = sqrt(25) = 5.0
    (let ((norm (compute-gradient-norm (list p1 p2))))
      (assert-approx norm 5.0 "Gradient norm computed correctly"))))

(define (test-clip-by-norm-no-clipping)
  "Test gradient clipping when norm is below threshold."
  (let* ((p1 (make-tensor32 (f32vector 0.0 0.0) '(2)))
         (g1 (f32vector 0.3 0.4)))
    
    (set-grad! p1 g1)
    
    ;; Norm = 0.5, max-norm = 1.0, no clipping needed
    (let ((norm (clip-gradients-by-norm! (list p1) 1.0)))
      (and (assert-approx norm 0.5 "Returned original norm")
           (assert-approx (f32vector-ref g1 0) 0.3
                         "Gradient unchanged")
           (assert-approx (f32vector-ref g1 1) 0.4
                         "Gradient unchanged")))))

(define (test-clip-by-norm-with-clipping)
  "Test gradient clipping when norm exceeds threshold."
  (let* ((p1 (make-tensor32 (f32vector 0.0 0.0) '(2)))
         (g1 (f32vector 3.0 4.0)))
    
    (set-grad! p1 g1)
    
    ;; Norm = 5.0, max-norm = 1.0, should scale by 1/5
    (let ((norm (clip-gradients-by-norm! (list p1) 1.0)))
      (and (assert-approx norm 5.0 "Returned original norm")
           (assert-approx (f32vector-ref g1 0) 0.6
                         "Gradient scaled down (3.0 * 0.2)")
           (assert-approx (f32vector-ref g1 1) 0.8
                         "Gradient scaled down (4.0 * 0.2)")))))

(define (test-clip-by-value)
  "Test element-wise gradient clipping."
  (let* ((p1 (make-tensor32 (f32vector 0.0 0.0 0.0) '(3)))
         (g1 (f32vector -2.0 0.3 5.0)))
    
    (set-grad! p1 g1)
    
    ;; Clip to [-1.0, 1.0]
    (let ((num-clipped (clip-gradients-by-value! (list p1) 1.0)))
      (and (assert-true (= num-clipped 2) "Two gradients clipped")
           (assert-approx (f32vector-ref g1 0) -1.0
                         "Negative clipped")
           (assert-approx (f32vector-ref g1 1) 0.3
                         "Small value unchanged")
           (assert-approx (f32vector-ref g1 2) 1.0
                         "Positive clipped")))))

;;; ==================================================================
;;; Integration Tests
;;; ==================================================================

(define (test-training-integration)
  "Test complete training utilities working together."
  (let* ((model (make-dense-layer 2 1 dtype: 'f32))
         (params (parameters model))
         (lr-schedule (make-cosine-warmup-schedule 1e-3 1e-5 100 10))
         (success #t))
    
    ;; Simulate training loop
    (do ((step 0 (+ step 1)))
        ((>= step 20))
      
      ;; Get learning rate
      (let ((lr (lr-schedule step)))
        
        ;; Create fake gradients
        (for-each
         (lambda (p)
           (let* ((shape (tensor-shape p))
                  (size (apply * shape))
                  (grad (make-f32vector size 2.0)))  ; Large gradients
             (set-grad! p grad)))
         params)

        ;; Clip gradients; afterwards the global norm is at most 1
        (clip-gradients-by-norm! params 1.0)
        (when (> (compute-gradient-norm params) (+ 1.0 1e-5))
          (set! success #f))))
    
    (assert-true success "Training integration successful")))

;;; ==================================================================
;;; Test Groups
;;; ==================================================================

(test-group "Constant Schedule"
  (test-constant-schedule))

(test-group "Linear Warmup"
  (test-linear-warmup))

(test-group "Cosine (No Warmup)"
  (test-cosine-schedule-no-warmup))

(test-group "Cosine (With Warmup)"
  (test-cosine-schedule-with-warmup))

(test-group "Cosine Warmup Wrapper"
  (test-cosine-warmup-wrapper))

(test-group "Step Decay"
  (test-step-decay))

(test-group "Step Decay with Warmup"
  (test-step-decay-with-warmup))

(test-group "Gradient Norm Computation"
  (test-gradient-norm-computation))

(test-group "Clip by Norm (No Clipping)"
  (test-clip-by-norm-no-clipping))

(test-group "Clip by Norm (With Clipping)"
  (test-clip-by-norm-with-clipping))

(test-group "Clip by Value"
  (test-clip-by-value))

(test-group "Training Integration"
  (test-training-integration))

(test-exit)

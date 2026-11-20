;; Comprehensive Test Suite for EMA Module
;; Tests exponential moving average functionality for TRM training

(import scheme)
(import (chicken base))
(import (chicken format))
(import (srfi 1))
(import (srfi 4))
(import test)
(import yasos)
(import nanograd-autograd)
(import nanograd-layer)
(import nanograd-ema)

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
;;; Test Cases
;;; ==================================================================

(define (test-ema-creation)
  "Test basic EMA object creation."
  (let* ((param1 (make-tensor32 (f32vector 1.0 2.0 3.0) '(3)))
         (param2 (make-tensor32 (f32vector 4.0 5.0) '(2)))
         (params (list param1 param2))
         (ema (make-ema params decay: 0.9)))
    
    (and (assert-true (ema? ema) "Created EMA object")
         (assert-approx (ema-decay ema) 0.9 "Correct decay rate")
         (assert-true (= (ema-num-updates ema) 0) "Initial update count is 0")
         (assert-true (= (length (ema-get-params ema)) 2) 
                     "Shadow params created"))))

(define (test-ema-deep-copy)
  "Test that shadow params are deep copies, not references."
  (let* ((param (make-tensor32 (f32vector 1.0 2.0 3.0) '(3)))
         (ema (make-ema (list param) decay: 0.9))
         (shadow (car (ema-get-params ema))))
    
    (and (assert-true (not (eq? param shadow))
                     "Shadow is different object")
         (assert-true (not (eq? (tensor-data param) (tensor-data shadow)))
                     "Shadow has separate data")
         (assert-approx (f32vector-ref (tensor-data shadow) 0) 1.0
                       "Shadow has same initial values")
         (assert-true (not (tensor-requires-grad? shadow))
                     "Shadow does not require gradients"))))

(define (test-ema-update-single)
  "Test single EMA update."
  (let* ((param (make-tensor32 (f32vector 0.0) '(1)))
         (ema (make-ema (list param) decay: 0.9)))
    
    ;; Update param to 10.0
    (f32vector-set! (tensor-data param) 0 10.0)
    (ema-update! ema (list param))
    
    ;; shadow = 0.9 * 0.0 + 0.1 * 10.0 = 1.0
    (let ((shadow-val (f32vector-ref (tensor-data (car (ema-get-params ema))) 0)))
      (and (assert-approx shadow-val 1.0 "First update correct")
           (assert-true (= (ema-num-updates ema) 1) "Update count incremented")))))

(define (test-ema-update-sequence)
  "Test sequence of EMA updates converging to target."
  (let* ((param (make-tensor32 (f32vector 0.0) '(1)))
         (ema (make-ema (list param) decay: 0.9)))
    
    ;; Update param to constant 10.0
    (f32vector-set! (tensor-data param) 0 10.0)
    
    ;; Multiple updates
    (do ((i 0 (+ i 1)))
        ((>= i 100))
      (ema-update! ema (list param)))
    
    ;; After many updates, shadow should approach 10.0
    ;; With decay=0.9, after 100 steps: shadow ≈ 9.99...
    (let ((shadow-val (f32vector-ref (tensor-data (car (ema-get-params ema))) 0)))
      (and (assert-true (> shadow-val 9.9) "EMA converged close to target")
           (assert-true (< shadow-val 10.0) "EMA hasn't exceeded target")
           (assert-true (= (ema-num-updates ema) 100) "Correct update count")))))

(define (test-ema-decay-effect)
  "Test effect of different decay rates."
  (let* ((param (make-tensor32 (f32vector 0.0) '(1)))
         (ema-low (make-ema (list param) decay: 0.5))   ; Fast adaptation
         (ema-high (make-ema (list param) decay: 0.99))) ; Slow adaptation
    
    ;; Update to 10.0 once
    (f32vector-set! (tensor-data param) 0 10.0)
    (ema-update! ema-low (list param))
    (ema-update! ema-high (list param))
    
    (let ((low-val (f32vector-ref (tensor-data (car (ema-get-params ema-low))) 0))
          (high-val (f32vector-ref (tensor-data (car (ema-get-params ema-high))) 0)))
      ;; low: 0.5*0 + 0.5*10 = 5.0
      ;; high: 0.99*0 + 0.01*10 = 0.1
      (and (assert-approx low-val 5.0 "Low decay adapts faster")
           (assert-approx high-val 0.1 "High decay adapts slower")))))

(define (test-ema-apply-restore)
  "Test applying EMA to model and restoring."
  (let* ((param (make-tensor32 (f32vector 1.0 2.0 3.0) '(3)))
         (ema (make-ema (list param) decay: 0.9)))
    
    ;; Update EMA
    (f32vector-set! (tensor-data param) 0 10.0)
    (ema-update! ema (list param))
    
    ;; Original param value
    (let ((orig-val (f32vector-ref (tensor-data param) 0)))
      
      ;; Apply EMA
      (ema-apply! ema (list param))
      
      (let ((applied-val (f32vector-ref (tensor-data param) 0)))
        
        ;; Restore
        (ema-restore! ema (list param))
        
        (let ((restored-val (f32vector-ref (tensor-data param) 0)))
          (and (assert-approx applied-val 1.9 "Applied EMA value correct" 0.1)
               (assert-approx restored-val orig-val "Restored to original")
               (assert-true (not (eq? orig-val applied-val))
                           "Applied value different from original")))))))

(define (test-ema-multiple-params)
  "Test EMA with multiple parameters."
  (let* ((param1 (make-tensor32 (f32vector 1.0) '(1)))
         (param2 (make-tensor32 (f32vector 2.0) '(1)))
         (param3 (make-tensor32 (f32vector 3.0) '(1)))
         (params (list param1 param2 param3))
         (ema (make-ema params decay: 0.9)))
    
    ;; Update all params
    (f32vector-set! (tensor-data param1) 0 10.0)
    (f32vector-set! (tensor-data param2) 0 20.0)
    (f32vector-set! (tensor-data param3) 0 30.0)
    
    (ema-update! ema params)
    
    (let ((shadows (ema-get-params ema)))
      (and (assert-approx 
            (f32vector-ref (tensor-data (car shadows)) 0) 
            1.9  ; 0.9*1 + 0.1*10
            "Param 1 EMA correct"
            0.1)
           (assert-approx 
            (f32vector-ref (tensor-data (cadr shadows)) 0)
            3.8  ; 0.9*2 + 0.1*20
            "Param 2 EMA correct"
            0.1)
           (assert-approx 
            (f32vector-ref (tensor-data (caddr shadows)) 0)
            5.7  ; 0.9*3 + 0.1*30
            "Param 3 EMA correct"
            0.1)))))

(define (test-ema-with-model)
  "Test EMA integration with actual model."
  (let* ((model (make-dense-layer 2 3 dtype: 'f32))
         (params (parameters model))
         (ema (make-ema params decay: 0.99)))
    
    ;; Simulate training updates
    (do ((i 0 (+ i 1)))
        ((>= i 10))
      ;; Fake gradient update (just modify params)
      (for-each 
       (lambda (p)
         (let ((data (tensor-data p))
               (size (apply * (tensor-shape p))))
           (do ((j 0 (+ j 1)))
               ((>= j size))
             (f32vector-set! data j (+ (f32vector-ref data j) 0.01)))))
       params)
      
      ;; Update EMA
      (ema-update! ema params))
    
    (and (assert-true (= (ema-num-updates ema) 10) "Correct number of updates")
         (assert-true (> (length (ema-get-params ema)) 0) "Shadow params exist"))))

(define (test-ema-schedule)
  "Test EMA decay schedule."
  (let ((schedule (make-ema-schedule init-decay: 0.0
                                    final-decay: 0.999
                                    warmup-steps: 100)))
    
    (and (assert-approx (schedule 0) 0.0 "Start at init-decay")
         (assert-approx (schedule 50) 0.4995 "Halfway point" 0.001)
         (assert-approx (schedule 100) 0.999 "End at final-decay")
         (assert-approx (schedule 200) 0.999 "Stay at final-decay"))))

;;; ==================================================================
;;; Test Groups
;;; ==================================================================

(test-group "EMA Creation"
  (test-ema-creation))

(test-group "Deep Copy Verification"
  (test-ema-deep-copy))

(test-group "Single EMA Update"
  (test-ema-update-single))

(test-group "EMA Update Sequence"
  (test-ema-update-sequence))

(test-group "Decay Rate Effects"
  (test-ema-decay-effect))

(test-group "Apply and Restore"
  (test-ema-apply-restore))

(test-group "Multiple Parameters"
  (test-ema-multiple-params))

(test-group "Model Integration"
  (test-ema-with-model))

(test-group "EMA Schedule"
  (test-ema-schedule))

(test-exit)

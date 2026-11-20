;; Comprehensive Test Suite for Functional Gradient Detaching
;; Tests all primitives, helpers, and TRM patterns with expected values

(import scheme
        (chicken base)
        (chicken format)
        (chicken flonum)
        (srfi 1)
        (srfi 4)
        test
        yasos
        blas
        nanograd-autograd
        nanograd-gradient-detach
        )

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (approx-equal? actual expected tolerance)
  (<= (abs (- actual expected)) tolerance))

(define-syntax test-approximate
  (syntax-rules ()
    ((test-approximate name expected actual tolerance)
     (test-assert name (approx-equal? actual expected tolerance)))))

(define (assert-true condition msg)
  (test-assert msg condition))

(define (assert-false condition msg)
  (test-assert msg (not condition)))

(define (assert-equal expected actual msg #!key (tolerance 1e-6))
  "Numbers are compared within TOLERANCE, other values with equal?."
  (if (and (number? expected) (number? actual))
      (test-approximate msg expected actual tolerance)
      (test msg expected actual)))

(define (assert-tensor-equal expected-list actual-tensor msg
                             #!key (tolerance 1e-6))
  "Compare the elements of ACTUAL-TENSOR with EXPECTED-LIST."
  (let* ((data (tensor-data actual-tensor))
         (actual-list (case (tensor-dtype actual-tensor)
                        ((f32) (f32vector->list data))
                        ((f64) (f64vector->list data)))))
    (assert-equal (length expected-list) (length actual-list)
                  (string-append msg " - length"))
    (for-each
     (lambda (expected actual idx)
       (assert-equal expected actual
                     (format #f "~A - element [~A]" msg idx)
                     tolerance: tolerance))
     expected-list
     actual-list
     (iota (length expected-list)))))

;;; ==================================================================
;;; Test 1: Core detach Primitive
;;; ==================================================================

(define (test-detach-basic)
  
  ;; Create tensor with gradients
  (define x (make-tensor32 (f32vector 1.0 2.0 3.0) '(3)))
  (assert-true (tensor-requires-grad? x)
               "Original tensor requires grad")
  
  ;; Detach it
  (define x-detached (detach x))
  (assert-false (tensor-requires-grad? x-detached)
                "Detached tensor does not require grad")
  
  ;; Data should be the same
  (assert-tensor-equal '(1.0 2.0 3.0) x-detached
                       "Detached tensor has same data")
  
  ;; Shape should be the same
  (assert-equal '(3) (tensor-shape x-detached)
                "Detached tensor has same shape")
  
  ;; Dtype should be the same
  (assert-equal 'f32 (tensor-dtype x-detached)
                "Detached tensor has same dtype"))

;;; ==================================================================
;;; Test 2: Detach with Operations
;;; ==================================================================

(define (test-detach-with-operations)
  
  ;; Create tensors
  (define x (make-tensor32 (f32vector 2.0 3.0) '(2)))
  (define y (add x x))  ; y = 2x, requires grad
  
  (assert-true (tensor-requires-grad? y)
               "y = 2x requires grad")
  (assert-tensor-equal '(4.0 6.0) y
                       "y has correct values")
  
  ;; Detach y
  (define y-detached (detach y))
  (assert-false (tensor-requires-grad? y-detached)
                "Detached y does not require grad")
  (assert-tensor-equal '(4.0 6.0) y-detached
                       "Detached y has same values")
  
  ;; Use detached y in further computation
  (define z (mul y-detached x))  ; z = y * x = 2x * x = 2x²
  ;; z should require grad (because x does), but gradient
  ;; should not flow back through the addition that created y
  (assert-true (tensor-requires-grad? z)
               "z requires grad (from x)")
  
  ;; Expected: z = 2x² = 2 * [2² 3²] = [8 18]
  (assert-tensor-equal '(8.0 18.0) z
                       "z = 2x² has correct values"))

;;; ==================================================================
;;; Test 3: Gradient Flow with Detach
;;; ==================================================================

(define (test-gradient-flow-with-detach)
  
  ;; Create computation graph:
  ;; x -> [add] -> y -> [detach] -> y' -> [mul with x] -> z
  ;;  \_______________________________________________/
  
  (define x (make-tensor32 (f32vector 2.0) '(1)))
  (define y (add x x))          ; y = 2x = 4.0
  (define y-det (detach y))      ; y' = y (detached)
  (define z (mul y-det x))       ; z = y' * x = 4.0 * 2.0 = 8.0
  
  (assert-tensor-equal '(8.0) z "z has correct value")
  
  ;; Backward pass
  (zero-grad! x)
  (backward! z)
  
  ;; Gradient: dz/dx = y' (from mul only, not from add)
  ;; Since y' = 4.0 and it's detached, gradient is just 4.0
  (let ((grad-data (tensor-grad x)))
    (assert-tensor-equal '(4.0) 
                        (make-tensor32 grad-data '(1))
                        "Gradient dz/dx = 4.0 (only through mul)"))
  
  ;; Without detach, gradient would be: d(y*x)/dx = y + x*dy/dx = y + x*2 = 4 + 2*2 = 8
  ;; With detach: d(y_det*x)/dx = y_det = 4
  )

;;; ==================================================================
;;; Test 4: detach-if Conditional
;;; ==================================================================

(define (test-detach-if)
  
  (define x (make-tensor32 (f32vector 1.0 2.0) '(2)))
  
  ;; Detach with condition true
  (define x-det-true (detach-if #t x))
  (assert-false (tensor-requires-grad? x-det-true)
                "detach-if #t removes gradients")
  
  ;; Detach with condition false
  (define x-det-false (detach-if #f x))
  (assert-true (tensor-requires-grad? x-det-false)
               "detach-if #f keeps gradients")
  
  ;; Conditional based on value
  (define (should-detach? epoch) (> epoch 5))
  (define x-early (detach-if (should-detach? 3) x))
  (define x-late (detach-if (should-detach? 10) x))
  
  (assert-true (tensor-requires-grad? x-early)
               "Early epoch keeps gradients")
  (assert-false (tensor-requires-grad? x-late)
                "Late epoch detaches gradients"))

;;; ==================================================================
;;; Test 5: detach-all
;;; ==================================================================

(define (test-detach-all)
  
  (define x (make-tensor32 (f32vector 1.0) '(1)))
  (define y (make-tensor32 (f32vector 2.0) '(1)))
  (define z (make-tensor32 (f32vector 3.0) '(1)))
  
  (define tensors (list x y z))
  (assert-true (every tensor-requires-grad? tensors)
               "All original tensors require grad")
  
  (define detached (detach-all tensors))
  (assert-false (any tensor-requires-grad? detached)
                "All detached tensors don't require grad")
  
  (assert-equal 3 (length detached)
                "detach-all returns same number of tensors")
  
  ;; Check values preserved
  (assert-tensor-equal '(1.0) (car detached) "First tensor value")
  (assert-tensor-equal '(2.0) (cadr detached) "Second tensor value")
  (assert-tensor-equal '(3.0) (caddr detached) "Third tensor value"))

;;; ==================================================================
;;; Test 6: iterate without Detaching
;;; ==================================================================

(define (test-iterate-without-detach)
  
  ;; Iterate: x -> x+1 -> x+2 -> x+3
  (define x-init (make-tensor32 (f32vector 0.0) '(1)))
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  
  (define result (iterate (lambda (x) (add x one))
                         x-init
                         3
                         detach?: #f))
  
  ;; Result should be 0 + 1 + 1 + 1 = 3.0
  (assert-tensor-equal '(3.0) result
                       "After 3 iterations, x = 3.0")
  
  ;; Result should still require grad
  (assert-true (tensor-requires-grad? result)
               "Result requires grad (no detaching)"))

;;; ==================================================================
;;; Test 7: iterate with Detaching
;;; ==================================================================

(define (test-iterate-with-detach)
  
  (define x-init (make-tensor32 (f32vector 0.0) '(1)))
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  
  (define result (iterate (lambda (x) (add x one))
                         x-init
                         3
                         detach?: #t))
  
  ;; Result should still be 0 + 1 + 1 + 1 = 3.0
  (assert-tensor-equal '(3.0) result
                       "After 3 iterations with detach, x = 3.0")
  
  ;; Result should NOT require grad (was detached each iteration)
  (assert-false (tensor-requires-grad? result)
                "Result doesn't require grad (detached each iter)"))

;;; ==================================================================
;;; Test 8: iterate Gradient Comparison
;;; ==================================================================

(define (test-iterate-gradient-comparison)
  
  ;; Setup: x -> [x*2] -> [x*2] -> [x*2]
  (define (double-tensor x)
    (let ((two (make-tensor32 (f32vector 2.0) '(1) requires-grad?: #f)))
      (let ((result (mul x two)))
        result
      )))
  
  ;; Without detaching - gradients flow through all operations
  (define x1 (make-tensor32 (f32vector 1.0) '(1)))
  (define result1 (iterate double-tensor x1 3 detach?: #f))
  ;; result1 = 1 * 2 * 2 * 2 = 8.0
  (assert-tensor-equal '(8.0) result1 "No detach: 1*2*2*2 = 8.0")
  
  (zero-grad! x1)
  (backward! result1)
  ;; Gradient: d(x*2*2*2)/dx = 8
  (assert-tensor-equal '(8.0) 
                      (make-tensor32 (tensor-grad x1) '(1))
                      "No detach: gradient = 8.0")
  
  ;; With detaching - gradients only from last operation
  (define x2 (make-tensor32 (f32vector 1.0) '(1)))
  (define result2 (iterate double-tensor x2 3 detach?: #t))
  ;; result2 value is same = 8.0, but it doesn't track gradients
  (assert-false (tensor-requires-grad? result2)
                "With detach: result doesn't require grad"))

;;; ==================================================================
;;; Test 9: iterate-multi
;;; ==================================================================

(define (test-iterate-multi)
  
  ;; State: (x, y) where each iteration: x' = x + y, y' = y + 1
  (define (update-states x y)
    (let ((one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f)))
      (list (add x y) (add y one))))
  
  (define x-init (make-tensor32 (f32vector 1.0) '(1)))
  (define y-init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Iteration 0: x=1, y=0
  ;; Iteration 1: x=1+0=1, y=0+1=1
  ;; Iteration 2: x=1+1=2, y=1+1=2
  ;; Iteration 3: x=2+2=4, y=2+1=3
  
  (define results (iterate-multi update-states 
                                (list x-init y-init)
                                3
                                detach?: #f))
  
  (assert-equal 2 (length results) "Returns 2 states")
  (assert-tensor-equal '(4.0) (car results) "x after 3 iterations = 4.0")
  (assert-tensor-equal '(3.0) (cadr results) "y after 3 iterations = 3.0"))

;;; ==================================================================
;;; Test 10: compute-detached
;;; ==================================================================

(define (test-compute-detached)
  
  (define x (make-tensor32 (f32vector 2.0 3.0) '(2)))
  (define y (compute-detached add x x))  ; y = 2x, detached
  
  (assert-false (tensor-requires-grad? y)
                "compute-detached result doesn't require grad")
  (assert-tensor-equal '(4.0 6.0) y
                       "compute-detached has correct values"))

;;; ==================================================================
;;; Test 11: TRM Recursive Phase - Single Cycle
;;; ==================================================================

(define (test-trm-recursive-phase-single)
  
  ;; Simple network: just add x and z
  (define (simple-net x y z)
    (add x z))
  
  (define x (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  (define y-init (make-tensor32 (f32vector 0.0) '(1)))
  (define z-init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Run with n=3 recursions, detached
  ;; z0 = 0
  ;; z1 = x + z0 = 1 + 0 = 1 (detached)
  ;; z2 = x + z1 = 1 + 1 = 2 (detached)
  ;; z3 = x + z2 = 1 + 2 = 3 (detached)
  ;; y_new = net(y, z3) = add x z3 = 1 + 3 = 4
  
  (let-values (((y-new z-new _) 
                (trm-recursive-phase simple-net x y-init z-init 3
                                     detach?: #t)))
    (assert-tensor-equal '(3.0) z-new "z after 3 recursions = 3.0")
    (assert-tensor-equal '(4.0) y-new "y_new = x + z = 1 + 3 = 4.0")))

;;; ==================================================================
;;; Test 12: TRM Recursive Phase - With/Without Detach
;;; ==================================================================

(define (test-trm-recursive-phase-detach-comparison)
  
  (define (net x y z)
    (add x z))
  
  (define x (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  (define y-init (make-tensor32 (f32vector 0.0) '(1)))
  (define z-init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; With detaching
  (let-values (((y1 z1 _)  
                (trm-recursive-phase net x y-init z-init 2
                                     detach?: #t)))
    (assert-false (tensor-requires-grad? z1)
                  "With detach: z doesn't require grad"))
  
  ;; Without detaching
  (let-values (((y2 z2 _) 
                (trm-recursive-phase net x y-init z-init 2
                                     detach?: #f)))
    (assert-true (tensor-requires-grad? z2)
                 "Without detach: z requires grad")))

;;; ==================================================================
;;; Test 13: TRM Full Forward - Multiple Phases
;;; ==================================================================

(define (test-trm-forward-with-phases)
  
  ;; Network that increments by 1
  (define (increment-net x y z)
    (let ((one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f)))
      (add z one)))
  
  (define x (make-tensor32 (f32vector 0.0) '(1) requires-grad?: #f))
  (define y-init (make-tensor32 (f32vector 0.0) '(1)))
  (define z-init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Run: n=2 recursions, T-detached=2, T-grad=1
  ;; Total cycles = 3
  ;; Each cycle: 2 z-updates + 1 y-update
  ;; After 3 cycles with n=2: z should increment 2*3 = 6 times
  ;; y gets updated once per cycle (from final z of that cycle)
  
  (let-values (((y-final z-final) 
                (trm-forward-with-phases increment-net x y-init z-init
                                         n: 2
                                         T-detached: 2
                                         T-grad: 1)))
    
    ;; After 3 cycles with 2 recursions each:
    ;; Each call to net increments by 1
    ;; Cycle 1: z: 0->1->2 (2 recursions), y: net(y, z) = 0+1 = 1
    ;; Cycle 2: z: 2->3->4 (2 recursions), y: net(y, z) = 4+1 = 5
    ;; Cycle 3: z: 4->5->6 (2 recursions), y: net(y, z) = 6+1 = 7
    
    (assert-tensor-equal '(6.0) z-final "z after 3 cycles = 6.0")
    (assert-tensor-equal '(7.0) y-final "y after 3 cycles = 7.0")))

;;; ==================================================================
;;; Test 14: TRM with Deep Supervision
;;; ==================================================================

(define (test-trm-with-supervision)
  
  (define (increment-net x y z)
    (let ((one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f)))
      (add y one)))  ; Increment y each time
  
  (define x (make-tensor32 (f32vector 0.0) '(1) requires-grad?: #f))
  (define y-init (make-tensor32 (f32vector 0.0) '(1)))
  (define z-init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Collect supervision signals
  (let-values (((y-final z-final y-history) 
                (trm-forward-with-phases increment-net x y-init z-init
                                         n: 1
                                         T-detached: 2
                                         T-grad: 1
                                         collect-supervision?: #t)))
    
    (assert-equal 3 (length y-history)
                  "Collected 3 supervision steps (2 detached + 1 grad)")
    
    ;; y increments by 1 each cycle
    (assert-tensor-equal '(1.0) (car y-history) "y after cycle 1 = 1.0")
    (assert-tensor-equal '(2.0) (cadr y-history) "y after cycle 2 = 2.0")
    (assert-tensor-equal '(3.0) (caddr y-history) "y after cycle 3 = 3.0")
    (assert-tensor-equal '(3.0) y-final "Final y = 3.0")))

;;; ==================================================================
;;; Test 15: Complex Gradient Flow
;;; ==================================================================

(define (test-complex-gradient-flow)
  
  ;; Create a multi-step computation with mixed detaching
  ;; a -> [+1] -> b -> [detach] -> c -> [*2] -> d
  ;;  \___________________________________/
  
  (define a (make-tensor32 (f32vector 1.0) '(1)))
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  (define two (make-tensor32 (f32vector 2.0) '(1) requires-grad?: #f))
  
  (define b (add a one))        ; b = a + 1 = 2.0
  (define c (detach b))         ; c = b (detached) = 2.0
  (define d (mul (add c a) two)) ; d = (c + a) * 2 = (2 + 1) * 2 = 6.0
  
  (assert-tensor-equal '(6.0) d "d = (c + a) * 2 = 6.0")
  
  ;; Backward
  (zero-grad! a)
  (backward! d)
  
  ;; Gradient: d/da = d((c + a) * 2)/da = 2 (only through add and mul, not through b)
  ;; If c weren't detached: d/da = d((a+1+a)*2)/da = 4
  (assert-tensor-equal '(2.0)
                      (make-tensor32 (tensor-grad a) '(1))
                      "Gradient with detach = 2.0 (not 4.0)"))

;;; ==================================================================
;;; Test 16: Utility Functions
;;; ==================================================================

(define (test-utility-functions)
  
  (define x-grad (make-tensor32 (f32vector 1.0) '(1)))
  (define y-grad (make-tensor32 (f32vector 2.0) '(1)))
  (define z-no-grad (make-tensor32 (f32vector 3.0) '(1) requires-grad?: #f))
  
  ;; Test tensors-require-grad?
  (assert-true (tensors-require-grad? (list x-grad y-grad))
               "All tensors require grad")
  (assert-false (tensors-require-grad? (list x-grad z-no-grad))
                "Not all tensors require grad")
  
  ;; Test any-requires-grad?
  (assert-true (any-requires-grad? (list x-grad z-no-grad))
               "At least one tensor requires grad")
  (assert-false (any-requires-grad? (list z-no-grad))
                "No tensor requires grad"))

;;; ==================================================================
;;; Test Groups
;;; ==================================================================

(test-group "detach - Basic Functionality"
  (test-detach-basic))

(test-group "detach - With Operations"
  (test-detach-with-operations))

(test-group "detach - Gradient Flow"
  (test-gradient-flow-with-detach))

(test-group "detach-if - Conditional Detaching"
  (test-detach-if))

(test-group "detach-all - Detach List of Tensors"
  (test-detach-all))

(test-group "iterate - Without Detaching (Full Gradients)"
  (test-iterate-without-detach))

(test-group "iterate - With Detaching (No Gradients)"
  (test-iterate-with-detach))

(test-group "iterate - Gradient Flow Comparison"
  (test-iterate-gradient-comparison))

(test-group "iterate-multi - Multiple State Variables"
  (test-iterate-multi))

(test-group "compute-detached - Single Operation"
  (test-compute-detached))

(test-group "trm-recursive-phase - Single Cycle"
  (test-trm-recursive-phase-single))

(test-group "trm-recursive-phase - Detach Comparison"
  (test-trm-recursive-phase-detach-comparison))

(test-group "trm-forward-with-phases - Complete TRM"
  (test-trm-forward-with-phases))

(test-group "trm-forward-with-phases - Deep Supervision"
  (test-trm-with-supervision))

(test-group "Complex Gradient Flow - Multi-Step"
  (test-complex-gradient-flow))

(test-group "Utility Functions"
  (test-utility-functions))

(test-exit)

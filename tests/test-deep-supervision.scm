;; Tests for General Deep Supervision Patterns
;; Demonstrates that these patterns work for models beyond TRM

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
;;; Test 1: iterate-supervised - Simple Refinement
;;; ==================================================================

(define (test-iterate-supervised-basic)
  
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  (define x-init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Simple increment function
  (define (increment x) (add x one))
  
  ;; Without collecting intermediates
  (define result1 (iterate-supervised increment x-init 5 detach?: #f))
  (assert-tensor-equal '(5.0) result1 "Final result = 5.0")
  (assert-true (tensor-requires-grad? result1)
               "Without detach, result requires grad")
  
  ;; With collecting intermediates
  (let-values (((final history)
                (iterate-supervised increment x-init 5
                                   detach?: #t
                                   collect-intermediates?: #t)))
    (assert-tensor-equal '(5.0) final "Collected: final = 5.0")
    (assert-equal 5 (length history) "Collected 5 intermediate states")
    (assert-tensor-equal '(1.0) (car history) "First intermediate = 1.0")
    (assert-tensor-equal '(5.0) (list-ref history 4) "Last intermediate = 5.0")))

;;; ==================================================================
;;; Test 2: Deep Equilibrium Model (DEQ) Pattern
;;; ==================================================================

(define (test-deq-pattern)
  
  ;; Simplified DEQ: state -> 0.9 * state + 0.1
  ;; Converges to 1.0
  (define (deq-step state)
    (let ((factor (make-tensor32 (f32vector 0.9) '(1) requires-grad?: #f))
          (offset (make-tensor32 (f32vector 0.1) '(1) requires-grad?: #f)))
      (add (mul state factor) offset)))
  
  (define init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Run many iterations (DEQ style)
  (define final (iterate-supervised deq-step init 50 detach?: #t))
  
  ;; Should be close to 1.0 (fixed point)
  (let ((value (f32vector-ref (tensor-data final) 0)))
    (assert-true (> value 0.99) "DEQ converged close to 1.0")
    (assert-true (< value 1.01) "DEQ within tolerance")))

;;; ==================================================================
;;; Test 3: Neural ODE Pattern
;;; ==================================================================

(define (test-neural-ode-pattern)
  
  ;; Simple ODE: dy/dt = -0.1 * y
  ;; Analytical solution: y(t) = y0 * exp(-0.1 * t)
  (define (ode-step state)
    (let ((decay (make-tensor32 (f32vector 0.9) '(1) requires-grad?: #f)))
      (mul state decay)))  ; Euler: y_new = y + dt * (-0.1 * y) ≈ 0.9 * y
  
  (define y0 (make-tensor32 (f32vector 10.0) '(1)))
  
  ;; Integrate with supervision at each step
  (let-values (((y-final trajectory)
                (iterate-supervised ode-step y0 10
                                   detach?: #f
                                   collect-intermediates?: #t)))
    
    (assert-equal 10 (length trajectory) "Collected 10 trajectory points")
    
    ;; First step: 10.0 * 0.9 = 9.0
    (assert-tensor-equal '(9.0) (car trajectory) 
                        "First trajectory point" tolerance: 0.01)
    
    ;; Check monotonic decrease
    (let loop ((traj trajectory) (prev 10.0))
      (when (not (null? traj))
        (let ((curr (f32vector-ref (tensor-data (car traj)) 0)))
          (assert-true (< curr (+ prev 0.01)) 
                      (format #f "Trajectory decreases at step ~A" 
                              (- 11 (length traj))))
          (loop (cdr traj) curr))))))

;;; ==================================================================
;;; Test 4: multi-phase-supervised - Two-Phase Training
;;; ==================================================================

(define (test-multi-phase-basic)
  
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #t))
  (define (increment x) (add x one))
  
  (define init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Phase 1: 10 iters detached, Phase 2: 5 iters with grad
  (define phases '((10 #t) (5 #f)))
  
  (define final (multi-phase-supervised increment init phases))
  
  ;; Should be 0 + 10 + 5 = 15.0
  (assert-tensor-equal '(15.0) final "Two phases: 10 + 5 = 15")
  (assert-true (tensor-requires-grad? final)
               "Final phase has gradients"))

;;; ==================================================================
;;; Test 5: multi-phase-supervised - Collecting Phase Outputs
;;; ==================================================================

(define (test-multi-phase-collect-phases)
  
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  (define (increment x) (add x one))
  
  (define init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Three phases with collection
  (let-values (((final phase-outputs)
                (multi-phase-supervised 
                  increment init
                  '((3 #t) (2 #t) (1 #f))
                  collect-final-only?: #t)))
    
    (assert-equal 3 (length phase-outputs) "Collected 3 phase outputs")
    (assert-tensor-equal '(3.0) (car phase-outputs) "After phase 1: 3")
    (assert-tensor-equal '(5.0) (cadr phase-outputs) "After phase 2: 5")
    (assert-tensor-equal '(6.0) (caddr phase-outputs) "After phase 3: 6")
    (assert-tensor-equal '(6.0) final "Final: 6")))

;;; ==================================================================
;;; Test 6: multi-phase-supervised - All Intermediates
;;; ==================================================================

(define (test-multi-phase-collect-all)
  
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  (define (increment x) (add x one))
  
  (define init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Collect every intermediate across all phases
  (let-values (((final all-intermediates)
                (multi-phase-supervised 
                  increment init
                  '((2 #t) (3 #f))
                  collect-per-phase?: #t)))
    
    ;; Should have 2 + 3 = 5 intermediates
    (assert-equal 5 (length all-intermediates) "Collected 5 intermediates")
    (assert-tensor-equal '(1.0) (car all-intermediates) "Intermediate 1")
    (assert-tensor-equal '(5.0) (list-ref all-intermediates 4) "Intermediate 5")
    (assert-tensor-equal '(5.0) final "Final = 5")))

;;; ==================================================================
;;; Test 7: recursive-refinement - Convergence
;;; ==================================================================

(define (test-recursive-refinement-convergence)
  
  ;; Function that converges to 1.0
  (define (refine-toward-one x)
    (let ((target (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
          (alpha (make-tensor32 (f32vector 0.5) '(1) requires-grad?: #f)))
      ;; x_new = x + 0.5 * (target - x) = 0.5*x + 0.5
      (add (mul x alpha) (mul target alpha))))
  
  ;; Convergence criterion: distance < 0.01
  (define (converged? old new)
    (let ((old-val (f32vector-ref (tensor-data old) 0))
          (new-val (f32vector-ref (tensor-data new) 0)))
      (< (abs (- new-val old-val)) 0.01)))
  
  (define init (make-tensor32 (f32vector 0.0) '(1)))
  
  (let-values (((final n-iters)
                (recursive-refinement refine-toward-one init 100
                                     convergence-fn: converged?
                                     detach?: #t)))
    
    (assert-true (< n-iters 100) "Converged before max iterations")
    (printf "  Info: Converged in ~A iterations\n" n-iters)
    
    (let ((final-val (f32vector-ref (tensor-data final) 0)))
      (assert-true (> final-val 0.95) "Converged close to 1.0")
      (assert-true (< final-val 1.05) "Within tolerance"))))

;;; ==================================================================
;;; Test 8: recursive-refinement - With History
;;; ==================================================================

(define (test-recursive-refinement-history)
  
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  (define (increment x) (add x one))
  
  (define init (make-tensor32 (f32vector 0.0) '(1)))
  
  ;; Run for fixed iterations with history
  (let-values (((final n-iters history)
                (recursive-refinement increment init 5
                                     collect?: #t)))
    
    (assert-equal 5 n-iters "Ran 5 iterations")
    ;; History includes initial state
    (assert-equal 6 (length history) "History has 6 states (init + 5)")
    (assert-tensor-equal '(0.0) (car history) "Initial state")
    (assert-tensor-equal '(5.0) (last history) "Final state")
    (assert-tensor-equal '(5.0) final "Final matches last history")))

;;; ==================================================================
;;; Test 9: Hierarchical Reasoning Model (HRM) Pattern
;;; ==================================================================

(define (test-hrm-pattern)
  
  ;; Simplified HRM: low-level and high-level reasoning
  ;; Low-level: fast iterations
  ;; High-level: slow iterations that inform low-level
  
  (define (low-level-update state high-level)
    (add state high-level))
  
  (define (high-level-update state)
    (let ((one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f)))
      (add state one)))
  
  ;; Simulate HRM: 3 high-level updates, each with 2 low-level updates
  (define low-init (make-tensor32 (f32vector 0.0) '(1)))
  (define high-init (make-tensor32 (f32vector 1.0) '(1)))
  
  (let loop ((low-state low-init)
             (high-state high-init)
             (h-step 0)
             (history '()))
    (if (= h-step 3)
        (begin
          (assert-equal 3 (length history) "3 high-level steps")
          ;; Low-level accumulated: 1 + 1 + 2 + 2 + 3 + 3 = 12
          (assert-tensor-equal '(12.0) low-state "HRM final low-level state"))
        (let* (;; Update high-level
               (new-high (high-level-update high-state))
               ;; Run low-level refinement with current high-level
               (refined-low (iterate-supervised 
                            (lambda (l) (low-level-update l high-state))
                            low-state
                            2
                            detach?: #t)))
          (loop refined-low
                new-high
                (+ h-step 1)
                (cons refined-low history))))))

;;; ==================================================================
;;; Test 10: Adversarial Training Pattern
;;; ==================================================================

(define (test-adversarial-pattern)
  
  ;; Generator updates with discriminator detached
  ;; Discriminator updates with generator detached
  
  (define gen-state (make-tensor32 (f32vector 1.0) '(1)))
  (define disc-state (make-tensor32 (f32vector 1.0) '(1)))
  
  (define (gen-update g)
    (let ((factor (make-tensor32 (f32vector 1.1) '(1) requires-grad?: #f)))
      (mul g factor)))
  
  (define (disc-update d)
    (let ((factor (make-tensor32 (f32vector 0.9) '(1) requires-grad?: #f)))
      (mul d factor)))
  
  ;; Alternating training: 3 rounds
  (let loop ((g gen-state) (d disc-state) (round 0))
    (if (= round 3)
        (begin
          ;; Gen: 1.0 * 1.1^3 ≈ 1.331
          (let ((g-val (f32vector-ref (tensor-data g) 0)))
            (assert-true (> g-val 1.3) "Generator increased")
            (assert-true (< g-val 1.4) "Generator in range"))
          ;; Disc: 1.0 * 0.9^3 ≈ 0.729
          (let ((d-val (f32vector-ref (tensor-data d) 0)))
            (assert-true (> d-val 0.7) "Discriminator decreased")
            (assert-true (< d-val 0.8) "Discriminator in range")))
        ;; Update generator with discriminator detached
        (let* ((g-new (gen-update g))
               (g-detached (detach g-new))
               ;; Update discriminator with generator detached
               (d-new (disc-update d)))
          (loop g-detached d-new (+ round 1))))))

;;; ==================================================================
;;; Test Groups
;;; ==================================================================

(test-group "iterate-supervised - Basic Usage"
  (test-iterate-supervised-basic))

(test-group "DEQ Pattern - Fixed Point Iteration"
  (test-deq-pattern))

(test-group "Neural ODE Pattern - Integration with Supervision"
  (test-neural-ode-pattern))

(test-group "multi-phase-supervised - Two-Phase Training"
  (test-multi-phase-basic))

(test-group "multi-phase-supervised - Collect Per Phase"
  (test-multi-phase-collect-phases))

(test-group "multi-phase-supervised - Collect All Intermediates"
  (test-multi-phase-collect-all))

(test-group "recursive-refinement - With Convergence Test"
  (test-recursive-refinement-convergence))

(test-group "recursive-refinement - Collect History"
  (test-recursive-refinement-history))

(test-group "HRM Pattern - Two-Level Reasoning"
  (test-hrm-pattern))

(test-group "Adversarial Training - Alternating Updates"
  (test-adversarial-pattern))

(test-exit)

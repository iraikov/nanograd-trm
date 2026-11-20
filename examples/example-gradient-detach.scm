;; Standalone Example: Gradient Detaching in Action
;; Demonstrates the key concepts with simple, understandable examples

(import scheme
        (chicken base)
        (chicken format)
        (srfi 4)
        nanograd-autograd
        nanograd-gradient-detach
        )

(define (print-section title)
  (printf "\n~A\n" title)
  )

(define (print-tensor-info name tensor)
  (let ((data (tensor-data tensor))
        (dtype (tensor-dtype tensor))
        (requires-grad (tensor-requires-grad? tensor)))
    (printf "  ~A:\n" name)
    (printf "    Value:         ~A\n" 
            (case dtype
              ((f32) (f32vector->list data))
              ((f64) (f64vector->list data))))
    (printf "    Requires grad: ~A\n" 
            (if requires-grad "YES" "NO"))))

(define (print-gradient name tensor)
  (if (tensor-grad tensor)
      (let ((grad (tensor-grad tensor))
            (dtype (tensor-dtype tensor)))
        (printf "    Gradient:      ~A\n"
                (case dtype
                  ((f32) (f32vector->list grad))
                  ((f64) (f64vector->list grad)))))
      (printf "    Gradient:      (none)\n")))

;;; ==================================================================
;;; Example 1: Basic Detaching
;;; ==================================================================

(define (example-1-basic-detach)
  (print-section "Example 1: Basic Detaching")
  
  (printf "Creating computation: z = (detach(2x)) * x\n")
  (printf "This means: gradients only flow through the multiplication,\n")
  (printf "not through the addition that created 2x.\n\n")
  
  ;; Create input
  (define x (make-tensor32 (f32vector 2.0) '(1)))
  (printf "Input:\n")
  (print-tensor-info "x" x)
  
  ;; Compute y = 2x (with gradients)
  (define y (add x x))
  (printf "\nAfter y = x + x:\n")
  (print-tensor-info "y" y)
  
  ;; Detach y
  (define y-detached (detach y))
  (printf "\nAfter detaching y:\n")
  (print-tensor-info "y-detached" y-detached)
  
  ;; Compute z = y-detached * x
  (define z (mul y-detached x))
  (printf "\nAfter z = y-detached * x:\n")
  (print-tensor-info "z" z)
  
  ;; Backward pass
  (printf "\nBackward pass:\n")
  (backward! z)
  
  (printf "\nGradients after backward:\n")
  (print-tensor-info "x" x)
  (print-gradient "x" x)
  
  (printf "\nExpected: dz/dx = y-detached = 4.0\n")
  (printf "Without detach it would be: dz/dx = 2*y = 8.0\n"))

;;; ==================================================================
;;; Example 2: Iterative Refinement
;;; ==================================================================

(define (example-2-iterative-refinement)
  (print-section "Example 2: Iterative Refinement")
  
  (printf "Starting with x=0, increment by 1 five times.\n")
  (printf "Compare with and without gradient detaching.\n\n")
  
  (define one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  
  ;; Without detaching
  (printf "WITHOUT detaching (gradients accumulate):\n")
  (define x1 (make-tensor32 (f32vector 0.0) '(1)))
  (define result1 (iterate (lambda (x) (add x one))
                          x1
                          5
                          detach?: #f))
  (print-tensor-info "result" result1)
  (printf "\n")
  
  ;; With detaching
  (printf "WITH detaching (no gradient accumulation):\n")
  (define x2 (make-tensor32 (f32vector 0.0) '(1)))
  (define result2 (iterate (lambda (x) (add x one))
                          x2
                          5
                          detach?: #t))
  (print-tensor-info "result" result2)
  
  (printf "\nBoth have same value (5.0), but different gradient tracking.\n")
  (printf "Detached version uses constant memory regardless of iterations!\n")
  )

;;; ==================================================================
;;; Example 3: Two-Phase Training (TRM Pattern)
;;; ==================================================================

(define (example-3-two-phase-training)
  (print-section "Example 3: Two-Phase Training (TRM Pattern)")
  
  (printf "Simulating TRM's approach:\n")
  (printf "  Phase 1: Explore without gradients (many iterations, cheap)\n")
  (printf "  Phase 2: Refine with gradients (few iterations, expensive)\n\n")
  
  ;; Simple network: multiply by 1.1
  (define (network state)
    (let ((factor (make-tensor32 (f32vector 1.1) '(1) requires-grad?: #f)))
      (mul state factor)))
  
  (define init (make-tensor32 (f32vector 1.0) '(1)))
  
  ;; Phase 1: Many iterations without gradients
  (printf "Phase 1: 10 iterations without gradients\n")
  (define after-phase1 (iterate network init 10 detach?: #t))
  (print-tensor-info "after phase 1" after-phase1)
  (printf "  Value: 1.0 * 1.1^10 ~~= 2.59\n\n")
  
  ;; Phase 2: Few iterations with gradients
  (printf "Phase 2: 3 iterations with gradients\n")
  (define final (iterate network after-phase1 3 detach?: #f))
  (print-tensor-info "final" final)
  (printf "  Value: 2.59 * 1.1^3 ~~= 3.45\n\n")
  
  )

;;; ==================================================================
;;; Example 4: Multi-State Iteration
;;; ==================================================================

(define (example-4-multi-state)
  (print-section "Example 4: Multi-State Iteration (y, z pattern)")
  
  (printf "Simulating TRM's y (answer) and z (reasoning) states.\n")
  (printf "Each iteration: z gets updated, y uses z.\n\n")
  
  ;; Update function: z increments, y = y + z
  (define (update-states y z)
    (let ((one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f)))
      (list (add y z) (add z one))))
  
  (define y-init (make-tensor32 (f32vector 0.0) '(1)))
  (define z-init (make-tensor32 (f32vector 1.0) '(1)))
  
  (printf "Initial state:\n")
  (print-tensor-info "y" y-init)
  (print-tensor-info "z" z-init)
  
  ;; Iterate 4 times
  (printf "\nAfter 4 iterations:\n")
  (define final-states (iterate-multi update-states
                                     (list y-init z-init)
                                     4
                                     detach?: #t))
  
  (define y-final (car final-states))
  (define z-final (cadr final-states))
  
  (print-tensor-info "y" y-final)
  (print-tensor-info "z" z-final)
  
  (printf "\nIteration trace:\n")
  (printf "  Start:      y=0, z=1\n")
  (printf "  Iteration 1: y=0+1=1,  z=1+1=2\n")
  (printf "  Iteration 2: y=1+2=3,  z=2+1=3\n")
  (printf "  Iteration 3: y=3+3=6,  z=3+1=4\n")
  (printf "  Iteration 4: y=6+4=10, z=4+1=5\n"))

;;; ==================================================================
;;; Example 5: TRM Recursive Phase
;;; ==================================================================

(define (example-5-trm-recursive-phase)
  (print-section "Example 5: TRM Recursive Phase")
  
  (printf "One complete TRM cycle:\n")
  (printf "  1. Update z multiple times (n recursions)\n")
  (printf "  2. Update y once using final z\n\n")
  
  ;; Simple network: add input
  (define (simple-net x y z)
    (add (add x y) z))
  
  (define x (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f))
  (define y-init (make-tensor32 (f32vector 0.0) '(1)))
  (define z-init (make-tensor32 (f32vector 0.0) '(1)))
  
  (printf "Initial:\n")
  (printf "  x = 1.0 (input, constant)\n")
  (print-tensor-info "y" y-init)
  (print-tensor-info "z" z-init)
  
  ;; Run one TRM phase with 3 z-updates
  (printf "\nRunning TRM phase with n=3 z-updates:\n")
  (let-values (((y-new z-new _)
                (trm-recursive-phase simple-net x y-init z-init 3
                                     detach?: #t)))
    
    (printf "\nAfter TRM phase:\n")
    (print-tensor-info "y" y-new)
    (print-tensor-info "z" z-new)
    
    (printf "\nHow it worked:\n")
    (printf "  z0 = 0\n")
    (printf "  z1 = net(x=1, y=0, z=0) = 1+0+0 = 1\n")
    (printf "  z2 = net(x=1, y=0, z=1) = 1+0+1 = 2\n")
    (printf "  z3 = net(x=1, y=0, z=2) = 1+0+2 = 3\n")
    (printf "  y_new = net(x=1, y=0, z=3) = 1+0+3 = 4\n")))

;;; ==================================================================
;;; Example 6: Complete TRM Forward
;;; ==================================================================

(define (example-6-complete-trm)
  (print-section "Example 6: Complete TRM Forward Pass")
  
  (printf "Full TRM training strategy:\n")
  (printf "  T-detached cycles: Run without gradients (memory efficient)\n")
  (printf "  T-grad cycles: Run with gradients (enables learning)\n\n")
  
  ;; Network that increments
  (define (increment-net x y z)
    (let ((one (make-tensor32 (f32vector 1.0) '(1) requires-grad?: #f)))
      (add z one)))
  
  (define x (make-tensor32 (f32vector 0.0) '(1) requires-grad?: #f))
  (define y-init (make-tensor32 (f32vector 0.0) '(1)))
  (define z-init (make-tensor32 (f32vector 0.0) '(1)))
  
  (printf "Configuration:\n")
  (printf "  n = 2 (recursions per cycle)\n")
  (printf "  T-detached = 2 (cycles without gradients)\n")
  (printf "  T-grad = 1 (cycles with gradients)\n\n")
  
  ;; Run with deep supervision
  (let-values (((y-final z-final y-history)
                (trm-forward-with-phases increment-net x y-init z-init
                                         n: 2
                                         T-detached: 2
                                         T-grad: 1
                                         collect-supervision?: #t)))
    
    (printf "Results:\n")
    (print-tensor-info "y-final" y-final)
    (print-tensor-info "z-final" z-final)
    
    (printf "\nSupervision history (y at each cycle):\n")
    (let loop ((history y-history) (cycle 1))
      (when (not (null? history))
        (printf "  Cycle ~A: " cycle)
        (let ((y-i (car history)))
          (printf "~A\n" 
                  (f32vector->list (tensor-data y-i))))
        (loop (cdr history) (+ cycle 1))))
    
    ))

;;; ==================================================================
;;; Main
;;; ==================================================================

(define (main)
  (printf "\n")
  (printf "Gradient Detaching Examples for Nanograd\n")
  
  ;; Run all examples
  (example-1-basic-detach)
  (example-2-iterative-refinement)
  (example-3-two-phase-training)
  (example-4-multi-state)
  (example-5-trm-recursive-phase)
  (example-6-complete-trm)
  )

;; Run when executed
(main)

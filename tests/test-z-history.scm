;;;; test-z-history.scm
;;;;
;;;; Tests for intermediate-state collection in nanograd-gradient-detach:
;;;; return-intermediates? in trm-recursive-phase, and the y- and z-history
;;;; flags of trm-forward-with-phases. Histories cover every cycle, detached
;;;; and gradient-carrying, in execution order.

(import scheme
        (chicken base)
        (chicken format)
        (srfi 1)
        (srfi 4)
        test
        yasos
        nanograd-autograd
        nanograd-gradient-detach)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (approx-equal? actual expected tolerance)
  (<= (abs (- actual expected)) tolerance))

(define-syntax test-approximate
  (syntax-rules ()
    ((test-approximate name expected actual tolerance)
     (test-assert name (approx-equal? actual expected tolerance)))))

(define tol 1e-6)

(define (scalar-value tensor)
  (f32vector-ref (tensor-data tensor) 0))

(define (scalar32 v)
  (make-tensor32 (f32vector v) '(1)))

(define (make-simple-net)
  "Test network (x y z) -> z + 1."
  (lambda (x y z)
    (add z (scalar32 1.0))))

(define (make-identity-net)
  "Test network (x y z) -> z."
  (lambda (x y z) z))

(define (count-requires-grad lst)
  (length (filter tensor-requires-grad? lst)))

(define (run-phases net z0 n T-detached T-grad
                    #!key (collect-y? #f) (collect-z? #f))
  "Call trm-forward-with-phases with x = 1, y-init = 0, z-init = Z0."
  (trm-forward-with-phases net (scalar32 1.0) (scalar32 0.0) (scalar32 z0)
                           n: n
                           T-detached: T-detached
                           T-grad: T-grad
                           collect-supervision?: collect-y?
                           collect-z-history?: collect-z?))

;;; ==================================================================
;;; trm-recursive-phase: Intermediate Collection
;;; ==================================================================

(test-group "trm-recursive-phase Intermediate Collection"

  (test-group "Without intermediates"
    (let-values (((y-new z-new z-intermediates)
                  (trm-recursive-phase (make-simple-net) (scalar32 1.0)
                                       (scalar32 0.0) (scalar32 0.0) 3
                                       detach?: #f
                                       return-intermediates?: #f)))
      (test "no intermediates are returned" #f z-intermediates)
      (test-approximate "z after 3 updates is 3" 3.0 (scalar-value z-new) tol)
      (test-approximate "y = z + 1 = 4" 4.0 (scalar-value y-new) tol)))

  (test-group "With intermediates"
    (let-values (((y-new z-new z-intermediates)
                  (trm-recursive-phase (make-simple-net) (scalar32 1.0)
                                       (scalar32 0.0) (scalar32 0.0) 3
                                       detach?: #f
                                       return-intermediates?: #t)))
      (test "three intermediate z-states" 3 (length z-intermediates))
      (test-approximate "first intermediate is 1" 1.0
                        (scalar-value (first z-intermediates)) tol)
      (test-approximate "second intermediate is 2" 2.0
                        (scalar-value (second z-intermediates)) tol)
      (test-approximate "third intermediate is 3" 3.0
                        (scalar-value (third z-intermediates)) tol)
      (test-approximate "final z equals the last intermediate"
                        (scalar-value (third z-intermediates))
                        (scalar-value z-new) tol)))

  (test-group "With intermediates and detach"
    (let-values (((y-new z-new z-intermediates)
                  (trm-recursive-phase (make-simple-net) (scalar32 1.0)
                                       (scalar32 0.0) (scalar32 0.0) 3
                                       detach?: #t
                                       return-intermediates?: #t)))
      (test "detached intermediates do not require grad" 0
            (count-requires-grad z-intermediates))
      (test-approximate "first intermediate is 1" 1.0
                        (scalar-value (first z-intermediates)) tol)
      (test-approximate "third intermediate is 3" 3.0
                        (scalar-value (third z-intermediates)) tol))))

;;; ==================================================================
;;; trm-forward-with-phases: No Collection
;;; ==================================================================

(test-group "trm-forward-with-phases No Collection"
  (let-values (((y z) (run-phases (make-simple-net) 0.0 2 1 1)))
    (test-assert "y is a tensor" (tensor? y))
    (test-assert "z is a tensor" (tensor? z))
    ;; 2 cycles x 2 updates
    (test-approximate "z is 4" 4.0 (scalar-value z) tol)))

;;; ==================================================================
;;; trm-forward-with-phases: Y-History Only
;;; ==================================================================

(test-group "trm-forward-with-phases Y-History Only"
  (let-values (((y z y-history)
                (run-phases (make-simple-net) 0.0 2 1 1 collect-y?: #t)))
    (test "one y per cycle over both phases" 2 (length y-history))
    (test-assert "entries are tensors" (every tensor? y-history))
    ;; cycle 1: z = 2, y = 3; cycle 2: z = 4, y = 5
    (test-approximate "first y is 3" 3.0 (scalar-value (first y-history)) tol)
    (test-approximate "last y is the final y" (scalar-value y)
                      (scalar-value (last y-history)) tol)))

;;; ==================================================================
;;; trm-forward-with-phases: Z-History Only
;;; ==================================================================

(test-group "trm-forward-with-phases Z-History Only"

  (test-group "One detached and one gradient cycle"
    (let-values (((y z z-history)
                  (run-phases (make-simple-net) 0.0 2 1 1 collect-z?: #t)))
      (test "n states per cycle over both phases" 4 (length z-history))
      (test-assert "entries are tensors" (every tensor? z-history))
      (test "values in execution order" '(1.0 2.0 3.0 4.0)
            (map scalar-value z-history))))

  (test-group "Several cycles per phase"
    (let-values (((y z z-history)
                  (run-phases (make-simple-net) 0.0 3 2 2 collect-z?: #t)))
      ;; (2 + 2) cycles x 3 updates
      (test "twelve states" 12 (length z-history))
      (test-approximate "first state is 1" 1.0
                        (scalar-value (list-ref z-history 0)) tol)
      (test-approximate "first gradient-phase state is 7" 7.0
                        (scalar-value (list-ref z-history 6)) tol)
      (test-approximate "last state is 12" 12.0
                        (scalar-value (list-ref z-history 11)) tol))))

;;; ==================================================================
;;; trm-forward-with-phases: Both Histories
;;; ==================================================================

(test-group "trm-forward-with-phases Both Histories"
  (let-values (((y z y-history z-history)
                (run-phases (make-simple-net) 0.0 2 1 1
                            collect-y?: #t collect-z?: #t)))
    (test "y-history has one entry per cycle" 2 (length y-history))
    (test "z-history has n entries per cycle" 4 (length z-history))
    (test-assert "all entries are tensors"
                 (every tensor? (append y-history z-history)))))

;;; ==================================================================
;;; Gradient Flow
;;; ==================================================================

(test-group "Z-History Gradient Flow"

  (test-group "Only gradient-phase states require grad"
    (let-values (((y z z-history)
                  (run-phases (make-simple-net) 0.0 2 1 1 collect-z?: #t)))
      (test "detached-phase states do not require grad" 0
            (count-requires-grad (take z-history 2)))
      (test "gradient-phase states require grad" 2
            (count-requires-grad (drop z-history 2)))))

  (test-group "Backward through the final y"
    (let-values (((y z z-history)
                  (run-phases (make-simple-net) 0.0 2 1 1 collect-z?: #t)))
      (test-assert "y requires grad" (tensor-requires-grad? y))
      (test-assert "backward completes" (begin (backward! y) #t)))))

;;; ==================================================================
;;; Long Runs
;;; ==================================================================

(test-group "Z-History Long Runs"
  (let-values (((y z z-history)
                (run-phases (make-simple-net) 0.0 10 100 1 collect-z?: #t)))
    ;; (100 + 1) cycles x 10 updates
    (test "one state per update" 1010 (length z-history))
    (test-approximate "final z is 1010" 1010.0 (scalar-value z) tol)
    (test-approximate "last state equals final z" (scalar-value z)
                      (scalar-value (last z-history)) tol)))

;;; ==================================================================
;;; Edge Cases
;;; ==================================================================

(test-group "Z-History Edge Cases"

  (test-group "n = 1"
    (let-values (((y z z-history)
                  (run-phases (make-simple-net) 0.0 1 1 1 collect-z?: #t)))
      (test "one state per cycle" 2 (length z-history))))

  (test-group "T-grad = 0"
    (let-values (((y z z-history)
                  (run-phases (make-simple-net) 0.0 2 3 0 collect-z?: #t)))
      (test "history holds the detached cycles only" 6 (length z-history))
      (test "no state requires grad" 0 (count-requires-grad z-history))
      (test-approximate "final z is 6" 6.0 (scalar-value z) tol)))

  (test-group "Identity network"
    (let-values (((y z z-history)
                  (run-phases (make-identity-net) 5.0 3 1 1 collect-z?: #t)))
      (test-assert "every state equals z-init"
                   (every (lambda (t) (approx-equal? (scalar-value t) 5.0 tol))
                          z-history)))))

(test-exit)

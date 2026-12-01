;; Gradient detaching and deep supervision for Nanograd

(module nanograd-gradient-detach
  (
   ;; Core primitives
   detach detach-if detach-all keep-data-only
   frozen-views

   ;; Higher-order iteration functions
   iterate iterate-multi
   
   ;; Computation helpers
   compute-detached map-detached fold-detached
   
   ;; General deep supervision patterns
   iterate-supervised multi-phase-supervised
   recursive-refinement
   
   ;; Illustrations of the general patterns on a three-variable recursion
   trm-recursive-phase trm-forward-with-phases
   
   ;; Utilities
   tensors-require-grad? any-requires-grad?
   )
  
  (import
   scheme
   (chicken base)
   (chicken format)
   (srfi 1)
   (srfi 4)
   yasos
   nanograd-autograd
   (prefix array-morphisms-grad am:)
   (only nanograd-array-morphisms lazy-tensor-morph-variable get-or-make-lazy)
   )

  ;;; ==================================================================
  ;;; Core Primitives
  ;;; ==================================================================

  (define (detach tensor)
    "Create a new tensor with same data but no gradient tracking.
     
     The returned tensor:
     - Has the same data (shared reference for efficiency)
     - Has the same shape and dtype
     - Has requires-grad? = #f
     - Will not accumulate gradients
     - Does not participate in backward pass
     
     Example:
       (define x (make-tensor32 (f32vector 1.0 2.0) '(2)))
       (define y (add x x))           ; y requires grad
       (define y-detached (detach y))  ; y-detached does not require grad
       (define z (mul y-detached x))   ; backward! z only flows through mul

     For a lazy tensor (nanograd-array-morphisms) the result is the lazy
     tensor of the same values under stop-gradient, so that the graph
     still computes them but no gradient flows back through them.
     "
    (if (lazy-tensor? tensor)
        (get-or-make-lazy (am:var-stop-gradient (lazy-tensor-morph-variable tensor)))
        (make-base-tensor (tensor-data tensor)
                          (tensor-shape tensor)
                          (tensor-dtype tensor)
                          #f)))  ; requires-grad? = #f

  (define (detach-if condition? tensor)
    "Conditionally detach a tensor based on a predicate.
      
     Example:
       (detach-if #t tensor)   ; Same as (detach tensor)
       (detach-if #f tensor)   ; Returns tensor unchanged
       (detach-if (> epoch 10) tensor)  ; Detach after epoch 10
     "
    (if condition? (detach tensor) tensor))

  (define (detach-all tensors)
    "Detach a list of tensors.
     Returns a new list with all tensors detached.
     
     Example:
       (define states (list x y z))
       (define detached-states (detach-all states))
     "
    (map detach tensors))

  (define (keep-data-only tensor)
    "Alias for detach - more descriptive in some contexts.
     Emphasizes that we're keeping only the data values,
     discarding gradient tracking.
     "
    (detach tensor))

  (define (frozen-views parameters)
    "Return frozen views of a list of parameter tensors, for running a
     network forward without building a backward graph.

     Each view has the shape and dtype of its parameter, shares the
     parameter's data vector and does not require gradients.  An
     operation whose inputs are all views (or other tensors without
     gradients) records no backward function, so a forward pass through
     the views allocates no gradient buffers or closures, and its
     outputs are identical to those of the live parameters.

     Optimizers and EMA write parameter data in place, so views made
     once stay current across training steps; they must be made again
     only if a parameter's data vector is replaced.

     Example:
       (define params (list w1 w2))
       (define frozen (frozen-views params))
       (define (net ps x) (relu (matmul-op x (car ps))))
       (net frozen x)   ; no graph
       (net params x)   ; graph, gradients reach w1
     "
    (map detach parameters))

  ;;; ==================================================================
  ;;; Higher-Order Iteration Functions
  ;;; ==================================================================

  (define (iterate f initial n #!key (detach? #f))
    "Apply function f to state n times, optionally detaching between iterations.
     
     Parameters:
       f        : state -> state (function to iterate)
       initial  : starting state
       n        : number of iterations
       detach?  : if #t, detach state between iterations
     
     Returns: final state after n iterations
     
     This is the key primitive for recursive models like TRM.
     With detach? = #t, gradients don't flow backward through iterations.
     
     Example - Without detaching (gradients flow through all iterations):
       (define result (iterate (lambda (x) (add x (make-tensor32 ...)))
                               x-init
                               10
                               detach?: #f))
     
     Example - With detaching (no gradient flow between iterations):
       (define result (iterate (lambda (z) (forward net x y z))
                               z-init
                               6
                               detach?: #t))
     "
    (let loop ((state initial) (i 0))
      (if (= i n)
          state
          (let ((next-state (f state)))
            ;; Only detach if NOT the final iteration
            (loop (if (and detach? (< (+ i 1) n)) (detach next-state) next-state)
                  (+ i 1))))))

  (define (iterate-multi f state-list n #!key (detach? #f))
    "Like iterate but for multiple state variables.
     Perfect for TRM's (y, z) pair or any multi-state recursion.
     
     Parameters:
       f          : (state1 state2 ...) -> (new-state1 new-state2 ...)
       state-list : initial list of states
       n          : number of iterations
       detach?    : if #t, detach all states between iterations
     
     Returns: list of final states after n iterations
     
     Example - TRM z-updates:
       (define (update-z-and-y y z)
         (let ((z-new (forward net-z x y z)))
           (list y z-new)))
       
       (define final-states (iterate-multi update-z-and-y
                                           (list y-init z-init)
                                           6
                                           detach?: #t))
     "
    (let loop ((states state-list) (i 0))
      (if (= i n)
          states
          (let ((next-states (apply f states)))
            (loop (if (and detach? (< (+ i 1) n)) (detach-all next-states) next-states)
                  (+ i 1))))))

  ;;; ==================================================================
  ;;; Computation Helpers
  ;;; ==================================================================

  (define (compute-detached f . args)
    "Apply function f to args, then detach the result.
     Useful for single operations that shouldn't track gradients.
     
     Example:
       (define y (compute-detached add x x))  ; y = 2x, no gradients
     
     This is equivalent to:
       (detach (add x x))
     
     But can be more readable in functional pipelines.
     "
    (detach (apply f args)))

  (define (map-detached f tensors)
    "Map function f over list of tensors, detaching each result.
     
     Example:
       (define normalized (map-detached 
                            (lambda (t) (div t norm-factor))
                            tensor-list))
     "
    (map (lambda (t) (detach (f t))) tensors))

  (define (fold-detached f init tensors #!key (detach-accumulator? #t))
    "Fold over tensors with optional detaching of accumulator.
     
     Parameters:
       f                    : (accumulator tensor) -> new-accumulator
       init                 : initial accumulator value
       tensors              : list of tensors to fold over
       detach-accumulator?  : if #t, detach accumulator each step
     
     Example - Sum tensors without gradient accumulation:
       (define total (fold-detached add zero-tensor tensor-list))
     "
    (fold (lambda (tensor acc)
            (let ((new-acc (f acc tensor)))
              (if detach-accumulator? (detach new-acc) new-acc)))
          init
          tensors))

  ;;; ==================================================================
  ;;; General Deep Supervision Patterns
  ;;; 
  ;;; These are domain-agnostic patterns for iterative refinement with
  ;;; intermediate supervision. They work for any model that:
  ;;;   - Performs iterative computation
  ;;;   - Needs supervision at intermediate steps
  ;;;   - Benefits from selective gradient detaching
  ;;;
  ;;; Examples: TRM, DEQ, HRM, Neural ODEs, iterative refinement
  ;;; ==================================================================

  (define (iterate-supervised f initial n 
                              #!key 
                              (detach? #f)
                              (collect-intermediates? #f))
    "General pattern for supervised iteration with optional checkpointing.
     
     This is the core abstraction for deep supervision: iterate a function
     while optionally collecting intermediate states for auxiliary losses.
     
     Parameters:
       f                       : state -> state (update function)
       initial                 : initial state
       n                       : number of iterations
       detach?                 : if #t, detach between iterations
       collect-intermediates?  : if #t, collect all intermediate states
     
     Returns:
       If collect-intermediates? = #f: final-state
       If collect-intermediates? = #t: (values final-state history)
       
       where history = (state-1 state-2 ... state-n)
     
     Examples:
       ;; Simple refinement without supervision
       (iterate-supervised refine-fn init 10 detach?: #t)
       
       ;; Collect for deep supervision loss
       (let-values (((final history)
                     (iterate-supervised refine-fn init 10
                                        detach?: #t
                                        collect-intermediates?: #t)))
         (compute-loss-over history targets))
       
       ;; DEQ: iterate to fixed point
       (iterate-supervised equilibrium-fn init 100 detach?: #t)
       
       ;; Neural ODE: integrate with supervision
       (let-values (((final trajectory)
                     (iterate-supervised ode-step init 50
                                        collect-intermediates?: #t)))
         ...)
     "
    (if collect-intermediates?
        ;; Collect all intermediate states
        (let loop ((state initial) (step 0) (history '()))
          (if (= step n)
              (values state (reverse history))
              (let ((next-state (f state)))
                (loop (if (and detach? (< (+ step 1) n)) (detach next-state) next-state)
                      (+ step 1)
                      (cons next-state history)))))
        
        ;; Just return final state
        (iterate f initial n detach?: detach?)))

  (define (multi-phase-supervised f initial phase-configs
                                  #!key
                                  (collect-per-phase? #f)
                                  (collect-final-only? #f))
    "General pattern for multi-phase iterative computation with supervision.
     
     Execute multiple phases of iteration with different gradient settings.
     This enables memory-efficient training: cheap exploration followed by
     expensive refinement with gradients.
     
     Parameters:
       f                   : state -> state (update function)
       initial             : initial state
       phase-configs       : list of (n-iterations detach?) pairs
       collect-per-phase?  : if #t, collect output after each phase
       collect-final-only? : if #t, collect only final outputs per phase
     
     Returns:
       If both collect flags #f: final-state
       If collect-per-phase?: (values final-state all-intermediates)
       If collect-final-only?: (values final-state phase-finals)
     
     Examples:
       ;; Two-phase training (exploration + refinement)
       (multi-phase-supervised 
         update-fn init
         '((100 #t)   ; Phase 1: 100 iters, detached
           (10 #f))   ; Phase 2: 10 iters, with gradients
         )
       
       ;; Three-phase with per-phase supervision
       (let-values (((final history)
                     (multi-phase-supervised
                       update-fn init
                       '((50 #t) (25 #t) (5 #f))
                       collect-final-only?: #t)))
         ;; history = (state-after-phase1 state-after-phase2 final)
         (compute-progressive-loss history targets))
       
       ;; DEQ with warmup
       (multi-phase-supervised
         eq-step init
         '((20 #t)    ; Warmup: 20 iters detached
           (50 #f))   ; Solve: 50 iters with gradients
         )
     "
    (cond
     ;; Collect all intermediates during all phases
     (collect-per-phase?
      (let loop ((state initial)
                 (remaining phase-configs)
                 (history '()))
        (if (null? remaining)
            (values state history)
            (let* ((phase (car remaining))
                   (n (car phase))
                   (detach? (cadr phase)))
              (let-values (((new-state intermediates)
                            (iterate-supervised f state n
                                              detach?: detach?
                                              collect-intermediates?: #t)))
                (loop new-state
                      (cdr remaining)
                      (append history intermediates)))))))
     
     ;; Collect only final state of each phase
     (collect-final-only?
      (let loop ((state initial)
                 (remaining phase-configs)
                 (phase-finals '()))
        (if (null? remaining)
            (values state (reverse phase-finals))
            (let* ((phase (car remaining))
                   (n (car phase))
                   (detach? (cadr phase))
                   (new-state (iterate-supervised f state n
                                                 detach?: detach?)))
              (loop new-state
                    (cdr remaining)
                    (cons new-state phase-finals))))))
     
     ;; Just return final state
     (else
      (fold (lambda (phase state)
              (let ((n (car phase))
                    (detach? (cadr phase)))
                (iterate-supervised f state n detach?: detach?)))
            initial
            phase-configs))))

  (define (recursive-refinement f initial max-iterations
                               #!key
                               (convergence-fn #f)
                               (detach? #t)
                               (collect? #f))
    "General pattern for recursive refinement until convergence.
     
     Iteratively refine a state until it converges or max iterations reached.
     Useful for fixed-point iterations, equilibrium models, or any
     refinement process with a stopping criterion.
     
     Parameters:
       f                 : state -> state (refinement function)
       initial           : initial state
       max-iterations    : maximum number of iterations
       convergence-fn    : (old-state new-state) -> boolean
                          Returns #t when converged. If #f, runs max iterations.
       detach?           : if #t, detach between iterations
       collect?          : if #t, collect all states until convergence
     
     Returns:
       If collect? = #f: (values final-state n-iterations)
       If collect? = #t: (values final-state n-iterations history)
     
     Examples:
       ;; Fixed-point iteration
       (define (converged? old new)
         (< (distance old new) 1e-6))
       
       (let-values (((final n-iters)
                     (recursive-refinement
                       equilibrium-fn init 1000
                       convergence-fn: converged?
                       detach?: #t)))
         ...)
       
       ;; Iterative refinement with supervision
       (let-values (((final n-iters history)
                     (recursive-refinement
                       refine-fn init 100
                       collect?: #t)))
         (compute-loss history targets))
     "
    (if collect?
        ;; With collection
        (let loop ((state initial) (iter 0) (history (list initial)))
          (if (>= iter max-iterations)
              (values state iter (reverse history))
              (let ((next-state (f state)))
                (if (and convergence-fn (convergence-fn state next-state))
                    (values next-state (+ iter 1) (reverse (cons next-state history)))
                    (loop (if detach? (detach next-state) next-state)
                          (+ iter 1)
                          (cons next-state history))))))
        
        ;; Without collection
        (let loop ((state initial) (iter 0))
          (if (>= iter max-iterations)
              (values state iter)
              (let ((next-state (f state)))
                (if (and convergence-fn (convergence-fn state next-state))
                    (values next-state (+ iter 1))
                    (loop (if detach? (detach next-state) next-state)
                          (+ iter 1))))))))

  ;;; ==================================================================
  ;;; Three-Variable Recursion Patterns (Illustrations)
  ;;;
  ;;; Two wrappers that illustrate the general patterns above on a
  ;;; recursion with three variables in the style of recursive reasoning
  ;;; models: an input x, an answer y and a latent state z, with several
  ;;; z updates followed by one y update per cycle, and cycles run first
  ;;; without and then with gradients.
  ;;;
  ;;; They are generic examples, not the Tiny Recursive Model algorithm.
  ;;; Their network takes (x y z) for every update, they cut the graph
  ;;; with detach after each step instead of running on detached
  ;;; parameters, and they collect histories of states.  The paper's
  ;;; recursion, where the answer update does not see x and detached
  ;;; cycles run on detached parameters and inputs, is
  ;;; trm-latent-recursion and trm-deep-recursion in the nanograd-trm
  ;;; module.
  ;;;
  ;;; Other models (DEQ, HRM, Neural ODEs, etc.) could have their own
  ;;; wrappers using the same general patterns above.
  ;;; ==================================================================

  (define (trm-recursive-phase net x y z n-recursions 
                               #!key 
                               (detach? #t)
                               (return-intermediates? #f))
    "Generic illustration of one cycle of a three-variable recursion:
     N-RECURSIONS updates of the latent state z, then one update of the
     answer y.  This is an example of the patterns in this module, not
     the Tiny Recursive Model algorithm; for that, see
     trm-latent-recursion in the nanograd-trm module.

     The cycle computes:
       repeat n-recursions times:
         z = net(x, y, z)    update the latent state
       y = net(x, y, z)      update the answer

     The same three-argument network makes both updates.  (In the
     paper's recursion the answer update takes only y and z.)

     Parameters:
       net                   : network (x y z) -> new state
       x                     : input tensor (constant)
       y                     : answer tensor
       z                     : latent state tensor
       n-recursions          : number of z updates
       detach?               : if #t, detach z after each update and
                               the new y
       return-intermediates? : if #t, also return the list of z states

     Returns three values:
       (values y-new z-new #f)         without intermediates
       (values y-new z-new z-history)  with intermediates

     Example:
       (let-values (((y-new z-new _)
                     (trm-recursive-phase net x y z 6 detach?: #t)))
         ...)
     
     For other models, create similar wrappers:
       - DEQ: (deq-phase net state n ...)
       - HRM: (hrm-phase net-L net-H z-L z-H ...)
       - Neural ODE: (ode-phase deriv-fn state dt steps ...)
     "
    ;; Step 1: Update z n times
    (define (z-update-step z-current)
      (let ((z-next (net x y z-current)))
        (if detach? (detach z-next) z-next)))
    
    ;; Iterate with optional intermediate collection
    (define (run-z-updates)
      (if return-intermediates?
          ;; Collect intermediates
          (let loop ((i 0)
                     (z-current z)
                     (intermediates '()))
            (if (>= i n-recursions)
                (values z-current (reverse intermediates))
                (let ((z-next (z-update-step z-current)))
                  (loop (+ i 1)
                        z-next
                        (cons z-next intermediates)))))
          ;; No collection - just iterate
          (let loop ((i 0)
                     (z-current z))
            (if (>= i n-recursions)
                (values z-current #f)
                (loop (+ i 1)
                      (z-update-step z-current))))))
    
    (let-values (((z-final z-intermediates) (run-z-updates)))
      
      ;; Step 2: Update y once using final z
      (define y-new (net x y z-final))
      (define y-final (if detach? (detach y-new) y-new))
      
      ;; Return based on collection flag
      (if return-intermediates?
          (values y-final z-final z-intermediates)
          (values y-final z-final #f))))
  
  
  (define (trm-forward-with-phases net x y-init z-init
                                   #!key
                                   (n 6)
                                   (T-detached 2)
                                   (T-grad 1)
                                   (collect-supervision? #f)
                                   (collect-z-history? #f))
    "Generic illustration of a multi-phase three-variable recursion:
     T-DETACHED cycles of trm-recursive-phase whose results are cut from
     the graph, then T-GRAD cycles that keep it, optionally collecting
     the answers and latent states along the way.  This is an example of
     the multi-phase pattern, not the Tiny Recursive Model algorithm;
     for that, see trm-deep-recursion in the nanograd-trm module, which
     runs its detached cycles on detached parameters and inputs and
     updates the answer from y and z only.

     The phases compute:
       repeat T-detached times:      results detached after each step
         repeat n times: z = net(x, y, z)
         y = net(x, y, z)
       repeat T-grad times:          with gradients
         repeat n times: z = net(x, y, z)
         y = net(x, y, z)

     Detaching the results stops gradients from reaching earlier
     cycles, but the network's parameters still take part in the graph
     of each step until it is cut.

     Parameters:
       net                : network (x y z) -> new state
       x                  : input tensor
       y-init             : initial answer
       z-init             : initial latent state
       n                  : z updates per cycle
       T-detached         : cycles whose results are detached
       T-grad             : cycles with gradients
       collect-supervision?: if #t, collect y after each cycle
       collect-z-history?: if #t, collect every z state
   
     Returns:
       both collect flags #f:      (values y-final z-final)
       collect-supervision? only:  (values y-final z-final y-history)
       collect-z-history? only:    (values y-final z-final z-history)
       both flags #t:              (values y-final z-final y-history z-history)

     For other multi-phase iterations, use multi-phase-supervised
     directly.

     Example:
       (let-values (((y z) (trm-forward-with-phases
                             net x y-init z-init
                             n: 6 T-detached: 2 T-grad: 1)))
         ...)

     Example, collecting the answer after each cycle:
       (let-values (((y z y-history)
                     (trm-forward-with-phases
                       net x y-init z-init
                       collect-supervision?: #t)))
         ...)
     
     Other model examples using general patterns:
       - DEQ: Use recursive-refinement for fixed-point iteration
       - HRM: Create hrm-forward using multi-phase-supervised
       - Neural ODE: Use iterate-supervised with ode integration
     "
      
  ;; Helper: Run one or more cycles
  (define (run-cycles T-count y-start z-start detach? collect-y? collect-z?)
    "Run T-count cycles from Y-START and Z-START, optionally collecting
     histories.  Returns: (values y-final z-final y-history z-history)"

    (let loop ((cycle 0)
               (y y-start)
               (z z-start)
               (y-acc (if collect-y? '() #f))
               (z-acc (if collect-z? '() #f)))
      
      (if (>= cycle T-count)
          ;; Done - return accumulated results
          (values y z
                  (if collect-y? (reverse y-acc) #f)
                  (if collect-z? (reverse z-acc) #f))
          
          ;; Execute one TRM recursive phase
          (let-values (((y-new z-new z-intermediates)
                        (trm-recursive-phase net x y z n 
                                             detach?: detach?
                                             return-intermediates?: collect-z?)))
            
            ;; Accumulate histories if requested
            (define new-y-acc
              (if collect-y?
                  (cons y-new y-acc)
                  #f))
            
            (define new-z-acc
              (if collect-z?
                  ;; Append all intermediate z-states from this cycle
                  (append (reverse z-intermediates) z-acc)
                  #f))
            
            ;; Continue to next cycle
            (loop (+ cycle 1)
                  y-new
                  z-new
                  new-y-acc
                  new-z-acc)))))
  
  ;; Phase 1: T-detached cycles
  ;; Collect if requested (for deep supervision over all cycles)
  (let-values (((y-det z-det y-hist-det z-hist-det)
                (run-cycles T-detached y-init z-init #t 
                           collect-supervision? 
                           collect-z-history?)))
    
    ;; Phase 2: T-grad cycles (with gradients)
    (let-values (((y-final z-final y-hist-grad z-hist-grad)
                  (run-cycles T-grad y-det z-det #f 
                            collect-supervision? 
                            collect-z-history?)))
      
      ;; Combine histories from both phases if collected
      (define y-history-combined
        (if collect-supervision?
            (append y-hist-det y-hist-grad)
            #f))
      
      (define z-history-combined
        (if collect-z-history?
            (append z-hist-det z-hist-grad)
            #f))
      
      ;; Return appropriate values based on collection flags
      (cond
        ;; Both histories requested
        ((and collect-supervision? collect-z-history?)
         (values y-final z-final y-history-combined z-history-combined))
        
        ;; Only y-history requested
        (collect-supervision?
         (values y-final z-final y-history-combined))
        
        ;; Only z-history requested
        (collect-z-history?
         (values y-final z-final z-history-combined))
        
        ;; No histories requested
        (else
         (values y-final z-final))))))


    
  ;;; ==================================================================
  ;;; Utilities
  ;;; ==================================================================

  (define (tensors-require-grad? tensors)
    "Check if all tensors in list require gradients.
     Returns #t only if ALL tensors require grad.
     "
    (every tensor-requires-grad? tensors))

  (define (any-requires-grad? tensors)
    "Check if any tensor in list requires gradients.
     Returns #t if at least one tensor requires grad.
     "
    (any tensor-requires-grad? tensors))

) ;; end module

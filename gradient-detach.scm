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
   
   ;; TRM-specific convenience wrappers (examples using general patterns)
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
     "
    (make-base-tensor (tensor-data tensor)
                      (tensor-shape tensor)
                      (tensor-dtype tensor)
                      #f))  ; requires-grad? = #f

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
  ;;; TRM-Specific Patterns (Example Usage of General Patterns)
  ;;;
  ;;; These are convenience wrappers that show how to use the general
  ;;; patterns for the Tiny Recursive Model (TRM) architecture.
  ;;;
  ;;; TRM has a specific structure:
  ;;;   - Three variables: x (input), y (answer), z (reasoning latent)
  ;;;   - Update pattern: n z-updates, then 1 y-update per cycle
  ;;;   - Training: T-detached cycles without gradients, T-grad with gradients
  ;;;
  ;;; Other models (DEQ, HRM, Neural ODEs, etc.) could have their own
  ;;; wrappers using the same general patterns above.
  ;;; ==================================================================

  (define (trm-recursive-phase net x y z n-recursions 
                               #!key 
                               (detach? #t)
                               (return-intermediates? #f))
    "TRM-specific convenience wrapper: Execute one TRM recursion phase.
     
     TRM has a specific three-variable structure (x, y, z) and update pattern.
     Other models would create their own wrappers using iterate-supervised
     and multi-phase-supervised.
     
     TRM recursion phase implements:
       for i in range(n):
         z = net(x, y, z)    # Update reasoning latent
       y = net(y, z)         # Update answer
     
     Parameters:
       net                   : TRM network (x y z) -> output
       x                     : input tensor (constant)
       y                     : answer/prediction tensor
       z                     : reasoning latent tensor
       n-recursions          : number of z-updates (typically 6 in TRM paper)
       detach?               : if #t, detach z between recursions
       return-intermediates? : if #t, return list of all z states
     
     Returns:
       If return-intermediates? = #f: (values y-new z-new '())
       If return-intermediates? = #t: (values y-new z-new z-history)
     
     Implementation note:
       This uses iterate-supervised for the z-updates.
     
     Example - Standard TRM cycle:
       (let-values (((y-new z-new) 
                     (trm-recursive-phase transformer x y z 6 
                                          detach?: #t)))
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
    "TRM-specific convenience wrapper: Complete TRM forward with multiple phases.
     
     This shows how TRM uses the general multi-phase pattern with its
     specific three-variable structure. Other models would create similar
     wrappers with their own variable structures.
     
     TRM training strategy:
       # T-detached cycles without gradients (memory efficient exploration)
       for cycle in range(T-detached):
         for step in range(n):
           z = net(x, y, z)  # detached
         y = net(y, z)
       
       # T-grad cycles with gradients (expensive but accurate learning)
       for cycle in range(T-grad):
         for step in range(n):
           z = net(x, y, z)  # with gradients
         y = net(y, z)
     
     Parameters:
       net                : TRM network (x y z) -> output
       x                  : input tensor
       y-init             : initial answer/prediction
       z-init             : initial reasoning latent
       n                  : recursions per cycle (typically 6 in TRM paper)
       T-detached         : cycles without gradients (typically 2)
       T-grad             : cycles with gradients (typically 1)
       collect-supervision?: if #t, collect y at each cycle for deep supervision
       collect-z-history?: Collect z-history for self-supervised losses
   
   Returns:
     - If both collect flags are #f: (values y-final z-final)
     - If only collect-supervision?: (values y-final z-final y-history)
     - If only collect-z-history?: (values y-final z-final z-history)
     - If both flags are #t: (values y-final z-final y-history z-history)
     
     Implementation note:
       This is a specialized wrapper. For general multi-phase iteration,
       use multi-phase-supervised directly.
     
     Example - Standard TRM forward:
       (let-values (((y z) (trm-forward-with-phases 
                             transformer x y-init z-init
                             n: 6 T-detached: 2 T-grad: 1)))
         ...)
     
     Example - Deep supervision training:
       (let-values (((y z y-history) 
                     (trm-forward-with-phases 
                       transformer x y-init z-init
                       collect-supervision?: #t)))
         (define loss (deep-supervision-loss y-history targets))
         ...)
     
     Other model examples using general patterns:
       - DEQ: Use recursive-refinement for fixed-point iteration
       - HRM: Create hrm-forward using multi-phase-supervised
       - Neural ODE: Use iterate-supervised with ode integration
     "
      
  ;; Helper: Run one or more TRM cycles
  (define (run-cycles T-count y-start z-start detach? collect-y? collect-z?)
    "Run T-count TRM cycles, optionally collecting histories.
     Returns: (values y-final z-final y-history z-history)"
    
    (let loop ((cycle 0)
               (y y-start)       ; FIXED: Now uses parameter instead of y-init
               (z z-start)       ; FIXED: Now uses parameter instead of z-init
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

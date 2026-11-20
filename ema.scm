;; Exponential Moving Average (EMA) Module for Nanograd
;; Critical for TRM training stability: 87.4% with EMA vs 79.9% without

(module nanograd-ema
  (
   ;; Core EMA operations
   make-ema
   ema-update!
   ema-apply!
   ema-restore!
   ema-get-params
   
   ;; EMA object protocol
   ema?
   ema-decay
   ema-num-updates
   
   ;; Utilities
   make-ema-schedule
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
  ;;; EMA Object Protocol
  ;;; ==================================================================

  (define-predicate ema?)
  (define-operation (ema-decay ema))
  (define-operation (ema-num-updates ema))
  (define-operation (ema-update! ema source-params))
  (define-operation (ema-apply! ema target-params))
  (define-operation (ema-restore! ema target-params))
  (define-operation (ema-get-params ema))

  ;;; ==================================================================
  ;;; Helper: Deep Copy Parameters
  ;;; ==================================================================

  (define (deep-copy-parameter param)
    "Create a deep copy of a parameter tensor.
     
     Copies both data and metadata but NOT gradient information.
     The copy will NOT require gradients (EMA parameters are frozen).
     "
    (let* ((data (tensor-data param))
           (shape (tensor-shape param))
           (dtype (tensor-dtype param))
           (size (apply * shape))
           ;; Create new data vector
           (new-data (case dtype
                       ((f32) (let ((v (make-f32vector size)))
                               (do ((i 0 (+ i 1)))
                                   ((>= i size) v)
                                 (f32vector-set! v i (f32vector-ref data i)))))
                       ((f64) (let ((v (make-f64vector size)))
                               (do ((i 0 (+ i 1)))
                                   ((>= i size) v)
                                 (f64vector-set! v i (f64vector-ref data i)))))
                       (else (error "Unsupported dtype for EMA" dtype)))))
      ;; Create tensor WITHOUT gradient tracking
      (make-base-tensor new-data shape dtype #f)))

  (define (deep-copy-parameters params)
    "Deep copy a list of parameter tensors."
    (map deep-copy-parameter params))

  ;;; ==================================================================
  ;;; Core EMA Implementation
  ;;; ==================================================================

  (define (make-ema model-params 
                    #!key 
                    (decay 0.999)
                    (name "EMA"))
    "Create an Exponential Moving Average tracker for model parameters.
     
     EMA maintains a shadow copy of parameters updated with:
       shadow = decay * shadow + (1 - decay) * current
     
     This provides a stable version of parameters for evaluation,
     significantly improving performance for small models like TRM.
     
     TRM Paper Results:
       - With EMA (decay=0.999): 87.4% accuracy
       - Without EMA: 79.9% accuracy
     
     Parameters:
       model-params : List of parameter tensors from the model
       decay        : Decay rate (typically 0.999 or 0.9999)
                      Higher = more momentum, slower adaptation
       name         : Name for debugging
     
     Returns: YASOS EMA object with methods:
       (ema-update! ema source-params)     ; Update shadow from source
       (ema-apply! ema target-params)      ; Copy shadow to target
       (ema-restore! ema original-params)  ; Restore from original
       (ema-get-params ema)                ; Get shadow parameters
     
     Usage Pattern:
       ;; Training loop
       (ema-update! ema (parameters model))  ; After optimizer step
       
       ;; Evaluation
       (ema-apply! ema (parameters model))   ; Use EMA params
       (define val-loss (evaluate model))
       (ema-restore! ema (parameters model)) ; Restore training params
     
     Mathematical Note:
       decay=0.999 means the EMA has an effective window of ~1000 updates
       (1/(1-decay) iterations). This smooths out short-term noise while
       tracking long-term trends.
     "
    (let ((shadow-params (deep-copy-parameters model-params))
          (backup-params '())
          (num-updates 0))
      
      (object
       ((ema? self) #t)
       
       ;; Get current decay rate
       ((ema-decay self) decay)
       
       ;; Get number of updates performed
       ((ema-num-updates self) num-updates)
       
       ;; Update shadow parameters from source
       ((ema-update! self source-params)
        "Update shadow parameters using EMA formula.
         
         shadow = decay * shadow + (1 - decay) * source
         
         This should be called after each optimizer step during training.
         "
        (unless (= (length shadow-params) (length source-params))
          (error "EMA parameter count mismatch" 
                 (length shadow-params) (length source-params)))
        
        (for-each
         (lambda (shadow source)
           (let* ((shadow-data (tensor-data shadow))
                  (source-data (tensor-data source))
                  (dtype (tensor-dtype shadow))
                  (size (apply * (tensor-shape shadow))))
             
             ;; In-place update: shadow = decay*shadow + (1-decay)*source
             (case dtype
               ((f32)
                (do ((i 0 (+ i 1)))
                    ((>= i size))
                  (f32vector-set! 
                   shadow-data i
                   (+ (* decay (f32vector-ref shadow-data i))
                      (* (- 1.0 decay) (f32vector-ref source-data i))))))
               
               ((f64)
                (do ((i 0 (+ i 1)))
                    ((>= i size))
                  (f64vector-set! 
                   shadow-data i
                   (+ (* decay (f64vector-ref shadow-data i))
                      (* (- 1.0 decay) (f64vector-ref source-data i))))))
               
               (else (error "Unsupported dtype for EMA update" dtype)))))
         
         shadow-params
         source-params)
        
        (set! num-updates (+ num-updates 1)))
       
       ;; Apply shadow parameters to target (for evaluation)
       ((ema-apply! self target-params)
        "Copy shadow parameters to target model for evaluation.
         
         This temporarily replaces the model's parameters with EMA versions.
         ALWAYS call ema-restore! afterwards to restore training parameters.
         
         Pattern:
           (ema-apply! ema (parameters model))
           (let ((loss (evaluate model val-data)))
             (ema-restore! ema (parameters model))
             loss)
         "
        (unless (= (length shadow-params) (length target-params))
          (error "EMA parameter count mismatch"
                 (length shadow-params) (length target-params)))
        
        ;; Backup current parameters
        (set! backup-params (deep-copy-parameters target-params))
        
        ;; Copy shadow to target
        (for-each
         (lambda (shadow target)
           (let* ((shadow-data (tensor-data shadow))
                  (target-data (tensor-data target))
                  (dtype (tensor-dtype target))
                  (size (apply * (tensor-shape target))))
             
             (case dtype
               ((f32)
                (do ((i 0 (+ i 1)))
                    ((>= i size))
                  (f32vector-set! target-data i 
                                 (f32vector-ref shadow-data i))))
               
               ((f64)
                (do ((i 0 (+ i 1)))
                    ((>= i size))
                  (f64vector-set! target-data i 
                                 (f64vector-ref shadow-data i))))
               
               (else (error "Unsupported dtype" dtype)))))
         
         shadow-params
         target-params))
       
       ;; Restore original parameters (after evaluation)
       ((ema-restore! self target-params)
        "Restore target model parameters from backup.
         
         Call this after ema-apply! and evaluation to resume training.
         "
        (unless (pair? backup-params)
          (error "No backup parameters to restore - call ema-apply! first"))
        
        (unless (= (length backup-params) (length target-params))
          (error "Backup parameter count mismatch"
                 (length backup-params) (length target-params)))
        
        ;; Restore from backup
        (for-each
         (lambda (backup target)
           (let* ((backup-data (tensor-data backup))
                  (target-data (tensor-data target))
                  (dtype (tensor-dtype target))
                  (size (apply * (tensor-shape target))))
             
             (case dtype
               ((f32)
                (do ((i 0 (+ i 1)))
                    ((>= i size))
                  (f32vector-set! target-data i 
                                 (f32vector-ref backup-data i))))
               
               ((f64)
                (do ((i 0 (+ i 1)))
                    ((>= i size))
                  (f64vector-set! target-data i 
                                 (f64vector-ref backup-data i))))
               
               (else (error "Unsupported dtype" dtype)))))
         
         backup-params
         target-params)
        
        ;; Clear backup
        (set! backup-params '()))
       
       ;; Get shadow parameters (read-only)
       ((ema-get-params self)
        "Get the current shadow parameters.
         
         Returns a list of EMA parameter tensors.
         These should NOT be modified directly.
         "
        shadow-params)
       
       ;; Name
       ((name self) name)
       )))

  ;;; ==================================================================
  ;;; EMA Decay Schedules
  ;;; ==================================================================

  (define (make-ema-schedule #!key 
                             (init-decay 0.0)
                             (final-decay 0.999)
                             (warmup-steps 2000))
    "Create a decay schedule that ramps from init-decay to final-decay.
     
     This can be useful for the beginning of training where you want
     the EMA to adapt more quickly (lower decay) and then stabilize
     (higher decay) later.
     
     Parameters:
       init-decay    : Starting decay (e.g., 0.0 = no momentum initially)
       final-decay   : Final decay (e.g., 0.999 = strong momentum)
       warmup-steps  : Steps to reach final decay
     
     Returns: Function (step -> decay-rate)
     
     Example:
       (define decay-fn (make-ema-schedule init-decay: 0.0 
                                          final-decay: 0.999
                                          warmup-steps: 2000))
       
       ;; In training loop:
       (let ((current-decay (decay-fn step)))
         (ema-update-with-decay! ema params current-decay))
     
     Note: This is optional. Most applications just use constant decay.
     "
    (lambda (step)
      (if (>= step warmup-steps)
          final-decay
          ;; Linear interpolation
          (+ init-decay
             (* (- final-decay init-decay)
                (/ step warmup-steps))))))

) ;; end module

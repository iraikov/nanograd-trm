;; Complete TRM Training Example
;; Demonstrates EMA, learning rate schedules, gradient clipping,
;; and deep supervision for Tiny Recursive Model training

(import scheme)
(import (chicken base))
(import (chicken format))
(import (srfi 1))
(import (srfi 4))
(import yasos)
(import nanograd-autograd)
(import nanograd-layer)
(import nanograd-mlp-mixer)
(import nanograd-gradient-detach)
(import nanograd-ema)
(import nanograd-training)
(import nanograd-optimizer)

;;; ==================================================================
;;; Deep Supervision Utilities
;;; ==================================================================

(define (deep-supervision-loss predictions
                               target
                               loss-fn
                               #!key (weights #f))
  "Compute loss with deep supervision at multiple steps.
     
   Deep supervision means computing loss at intermediate predictions,
   not just the final output. This is critical for TRM training.
     
   Formula:
       L_total = sum_i w_i * loss_fn(predictions[i], target)
     
   Parameters:
       predictions : List of prediction tensors at each supervision step
       target      : Ground truth tensor
       loss-fn     : Loss function (pred, target) -> scalar loss
       weights     : Optional list of weights for each step
                     If #f, uses equal weights
                     If provided, must have same length as predictions
     
  Returns: Total weighted loss (scalar tensor)
     
     Example - Equal weights:
       (define total-loss
         (deep-supervision-loss 
           predictions target cross-entropy-loss))
     
     Example - Progressive weighting (later steps more important):
       (define weights '(0.1 0.2 0.3 0.4))  ; Sum to 1.0
       (define total-loss
         (deep-supervision-loss 
           predictions target cross-entropy-loss
           weights: weights))
     
     TRM Paper: Uses N_sup=16 supervision steps with equal weights
     "
  (let* ((n-steps (length predictions))
         ;; Use equal weights if not provided
         (step-weights (or weights
                           (make-list n-steps (/ 1.0 n-steps)))))
    
    (unless (= (length step-weights) n-steps)
      (error "Weight count must match prediction count"
             (length step-weights) n-steps))
    
    ;; Compute weighted sum of losses
    (fold (lambda (pred weight acc-loss)
            (let ((step-loss (loss-fn pred target)))
              (if (not acc-loss)
                  (scale-op step-loss weight)
                  (add acc-loss (scale-op step-loss weight)))))
          #f  ; Initial accumulator
          predictions
          step-weights)))

(define (weighted-supervision-loss predictions
                                   target
                                   loss-fn
                                   weight-fn)
  "Compute deep supervision loss with custom weighting function.
     
   More flexible than deep-supervision-loss - allows
   weight to depend on step index.
     
   Parameters:
       predictions : List of prediction tensors
       target      : Ground truth tensor
       loss-fn     : Loss function (pred, target) -> loss
       weight-fn   : Function (step-index, n-steps) -> weight
     
   Returns: Total weighted loss
     
     Example - Exponential weighting (later steps exponentially more important):
       (define (exp-weight step n-steps)
         (/ (exp (/ step 10.0))
            (apply + (map (lambda (i) (exp (/ i 10.0)))
                         (iota n-steps)))))
       
       (weighted-supervision-loss 
         predictions target cross-entropy-loss exp-weight)
     
     Example - Linear weighting:
       (define (linear-weight step n-steps)
         (/ (+ step 1) (/ (* n-steps (+ n-steps 1)) 2)))
       
       (weighted-supervision-loss 
         predictions target mse-loss linear-weight)
     "
  (let* ((n-steps (length predictions))
         (weights (map (lambda (i) (weight-fn i n-steps))
                       (iota n-steps))))
    (deep-supervision-loss predictions target loss-fn
                           weights: weights)))


;;; ==================================================================
;;; Basic Training Loop with EMA and LR Schedule
;;; ==================================================================

(define (example-basic-training)
  "Demonstrate basic training with EMA and learning rate scheduling."

  (printf "Basic Training with EMA and LR Schedule~%~%")
  
  ;; Create a simple model
  (define model (make-dense-layer 10 10 dtype: 'f32 name: "SimpleModel"))
  (define params (parameters model))
  
  ;; Create optimizer
  (define optimizer (make-adam params learning-rate: 1e-3))
  
  ;; Create EMA with decay=0.999 (TRM paper setting)
  (define ema (make-ema params decay: 0.999 name: "ModelEMA"))
  
  ;; Create learning rate schedule (TRM-style)
  (define lr-schedule 
    (make-cosine-warmup-schedule 
     1e-4    ; max-lr
     1e-6    ; min-lr
     1000    ; total-steps
     100))   ; warmup-steps
  
  (printf "Training for 50 steps...~%")
  
  ;; Training loop
  (do ((step 0 (+ step 1)))
      ((>= step 50))
    
    ;; Get current learning rate
    (let ((lr (lr-schedule step)))
      
      ;; Update optimizer learning rate
      (set-learning-rate! optimizer lr)
      
      ;; Create dummy input and target
      (let* ((input (make-tensor32 (make-f32vector 10 1.0) '(10)))
             (target (make-tensor32 (make-f32vector 10 0.5) '(10)))
             ;; Forward pass
             (output (forward model input))
             ;; Compute loss
             (loss (mse-loss output target)))
        
        ;; Backward pass
        (backward! loss)
        
        ;; Clip gradients
        (let ((grad-norm (clip-gradients-by-norm! params 1.0)))
          
          ;; Optimizer step
          (step! optimizer)
          
          ;; Update EMA
          (ema-update! ema params)
          
          ;; Zero gradients
          (zero-grad-layer! model)
          
          ;; Print progress every 10 steps
          (when (= (modulo step 10) 0)
            (printf "Step ~A: LR=~A, GradNorm=~A, Loss=~A~%"
                    step
                    lr
                    grad-norm
                    (f32vector-ref (tensor-data loss) 0)))))))
  
  (printf "~%Training complete!~%")
  (printf "  EMA updates: ~A~%" (ema-num-updates ema))
  (printf "  EMA decay: ~A~%~%" (ema-decay ema)))

;;; ==================================================================
;;; TRM Training with Deep Supervision
;;; ==================================================================

(define (example-trm-deep-supervision)
  "Demonstrate TRM training with deep supervision and gradient detaching."
  (printf "TRM with Deep Supervision~%")
  
  ;; Create TRM network (2-layer MLP-Mixer as in paper)
  (define trm-net 
    (make-mlp-mixer 
     36        ; 6x6 grid = 36 patches
     64        ; 64 features
     2         ; 2 blocks
     use-rmsnorm: #t
     dtype: 'f32
     name: "TRM-Net"))
  
  (define params (parameters trm-net))
  
  ;; Create optimizer (AdamW-style)
  (define optimizer (make-adam params learning-rate: 1e-4))
  
  ;; Create EMA
  (define ema (make-ema params decay: 0.999))
  
  ;; Learning rate schedule
  (define lr-schedule
    (make-cosine-warmup-schedule 1e-4 1e-6 1000 100))
  
  (printf "Training TRM with deep supervision...~%")
  (printf "Architecture: 36 patches, 64 features, 2 blocks~%")
  (printf "Supervision: 4 steps per cycle~%~%")
  
  ;; TRM update function
  (define (trm-step x y z)
    "Single TRM reasoning step."
    (forward trm-net (add (add x y) z)))
  
  ;; Training loop
  (do ((epoch 0 (+ epoch 1)))
      ((>= epoch 10))
    
    (let ((lr (lr-schedule epoch)))
      (set-learning-rate! optimizer lr)
      
      ;; Create dummy data
      (let* ((x (make-tensor32 (make-f32vector (* 36 64) 0.5) '(36 64)))
             (y-init (make-tensor32 (make-f32vector (* 36 64) 0.0) '(36 64)))
             (z-init (make-tensor32 (make-f32vector (* 36 64) 0.0) '(36 64)))
             (target (make-tensor32 (make-f32vector (* 36 64) 1.0) '(36 64))))
        
        ;; TRM forward with deep supervision
        (let-values (((y-final z-final y-history)
                      (trm-forward-with-phases
                       (lambda (x y z) (trm-step x y z))
                       x y-init z-init
                       n: 4              ; 4 z-updates per cycle
                       T-detached: 2     ; 2 detached cycles
                       T-grad: 1         ; 1 cycle with gradients
                       collect-supervision?: #t)))
          
          ;; Compute deep supervision loss
          (let ((total-loss
                 (deep-supervision-loss
                  y-history
                  target
                  (lambda (pred tgt) (mse-loss pred tgt)))))
            
            ;; Backward
            (backward! total-loss)
            
            ;; Clip gradients (TRM uses max-norm=1.0)
            (let ((grad-norm (clip-gradients-by-norm! params 1.0)))
              
              ;; Optimizer step
              (step! optimizer)
              
              ;; Update EMA
              (ema-update! ema params)
              
              ;; Zero gradients
              (zero-grad-layer! trm-net)
              
              (printf "Epoch ~A: Loss=~A, GradNorm=~A, LR=~A~%"
                      epoch
                      (f32vector-ref (tensor-data total-loss) 0)
                      grad-norm
                      lr)))))))
  
  (printf "~%TRM training complete~%~%"))

;;; ==================================================================
;;; Evaluation with EMA Parameters
;;; ==================================================================

(define (example-ema-evaluation)
  "Demonstrate evaluation using EMA parameters."
  (printf "Example 3: Evaluation with EMA Parameters~%")
  
  ;; Create model
  (define model (make-dense-layer 5 5 dtype: 'f32))
  (define params (parameters model))
  
  ;; Create EMA
  (define ema (make-ema params decay: 0.99))
  
  ;; Simulate some training (just update EMA)
  (printf "Simulating 20 training steps...~%")
  (do ((i 0 (+ i 1)))
      ((>= i 20))
    ;; Fake parameter update
    (for-each
     (lambda (p)
       (let ((data (tensor-data p))
             (size (apply * (tensor-shape p))))
         (do ((j 0 (+ j 1)))
             ((>= j size))
           (f32vector-set! data j (+ (f32vector-ref data j) 0.1)))))
     params)
    
    ;; Update EMA
    (ema-update! ema params))
  
  (printf "Training complete. EMA updates: ~A~%~%" (ema-num-updates ema))
  
  ;; Evaluation with training parameters
  (printf "Evaluating with TRAINING parameters...~%")
  (let* ((test-input (make-tensor32 (make-f32vector 5 1.0) '(5)))
         (train-output (forward model test-input))
         (train-mean (/ (apply + 
                              (map (lambda (i) 
                                    (f32vector-ref (tensor-data train-output) i))
                                   (iota 5)))
                       5.0)))
    (printf "  Mean output: ~A~%" train-mean))
  
  ;; Evaluation with EMA parameters
  (printf "~%Evaluating with EMA parameters...~%")
  (ema-apply! ema params)  ; Apply EMA params
  (let* ((test-input (make-tensor32 (make-f32vector 5 1.0) '(5)))
         (ema-output (forward model test-input))
         (ema-mean (/ (apply + 
                            (map (lambda (i) 
                                  (f32vector-ref (tensor-data ema-output) i))
                                 (iota 5)))
                     5.0)))
    (printf "  Mean output: ~A~%" ema-mean))
  (ema-restore! ema params)  ; Restore training params
  
  )

;;; ==================================================================
;;; Custom Weighted Deep Supervision
;;; ==================================================================

(define (example-weighted-supervision)
  "Demonstrate deep supervision with progressive weighting."
  (printf "Weighted Deep Supervision~%")
  
  ;; Create predictions at different steps
  (define pred-1 (make-tensor32 (f32vector 1.0) '(1)))
  (define pred-2 (make-tensor32 (f32vector 1.5) '(1)))
  (define pred-3 (make-tensor32 (f32vector 1.8) '(1)))
  (define pred-4 (make-tensor32 (f32vector 2.0) '(1)))
  (define target (make-tensor32 (f32vector 2.0) '(1)))
  
  (define predictions (list pred-1 pred-2 pred-3 pred-4))
  
  ;; Equal weights
  (printf "Equal weights:~%")
  (let ((loss (deep-supervision-loss
               predictions target
               (lambda (p t) (mse-loss p t)))))
    (printf "  Total loss: ~A~%"
            (f32vector-ref (tensor-data loss) 0)))
  
  ;; Progressive weights (later steps more important)
  (printf "~%Progressive weights (0.1, 0.2, 0.3, 0.4):~%")
  (let ((loss (deep-supervision-loss
               predictions target
               (lambda (p t) (mse-loss p t))
               weights: '(0.1 0.2 0.3 0.4))))
    (printf "  Total loss: ~A~%"
            (f32vector-ref (tensor-data loss) 0)))
  
  ;; Custom weighting function (exponential)
  (printf "~%Exponential weighting:~%")
  (let ((loss (weighted-supervision-loss
               predictions target
               (lambda (p t) (mse-loss p t))
               (lambda (step n-steps)
                 ;; Exponential weighting
                 (/ (exp (/ step 2.0))
                    (apply + (map (lambda (i) (exp (/ i 2.0)))
                                 (iota n-steps))))))))
    (printf "  Total loss: ~A~%"
            (f32vector-ref (tensor-data loss) 0)))
  
  )

;;; ==================================================================
;;; Complete TRM Training Recipe
;;; ==================================================================

(define (example-complete-trm-recipe)
  "Complete TRM training recipe as described in the paper."
  (printf "Example 5: Complete TRM Training Recipe~%")
  
  (printf "TRM Paper Configuration:~%")
  (printf "  - Architecture: MLP-Mixer (6x6 grid, 128 features, 2 blocks)~%")
  (printf "  - Optimizer: AdamW, LR=1e-4~%")
  (printf "  - LR Schedule: Cosine with 2K warmup, 60K total~%")
  (printf "  - Gradient Clipping: max-norm=1.0~%")
  (printf "  - EMA: decay=0.999~%")
  (printf "  - Deep Supervision: N_sup=16 steps~%")
  (printf "  - Recursion: T=3 cycles (2 detached + 1 gradient)~%")
  (printf "  - Per cycle: n=7 z-updates + 1 y-update~%~%")
  
  ;; Model
  (define model
    (make-mlp-mixer 36 128 2 use-rmsnorm: #t dtype: 'f32))
  
  (define params (parameters model))
  
  ;; Optimizer (AdamW would include weight decay)
  (define optimizer (make-adam params learning-rate: 1e-4))
  
  ;; EMA (critical for performance!)
  (define ema (make-ema params decay: 0.999))
  
  ;; Learning rate schedule
  (define lr-schedule
    (make-cosine-warmup-schedule 
     1e-4     ; max-lr (paper setting)
     1e-6     ; min-lr
     60000    ; total steps (paper: 60K)
     2000))   ; warmup steps (paper: 2K)
  
  )

;;; ==================================================================
;;; Run All Examples
;;; ==================================================================

(define (run-all-examples)
  "Run all training examples."
  (example-basic-training)
  (example-trm-deep-supervision)
  (example-ema-evaluation)
  (example-weighted-supervision)
  (example-complete-trm-recipe)
  
  )

;; Run when loaded
(run-all-examples)

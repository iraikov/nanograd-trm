;;;; self-supervised-loss.scm
;;;;
;;;; Self-supervised loss functions for recursive networks.
;;;; These losses operate on reasoning states (z) to structure and
;;;; constrain the reasoning process.
;;;;
;;;; Key principle: Self-supervised losses derive signal from data
;;;; structure itself, not from external labels.
;;;;
;;;; Every loss returns a shape-(1) tensor with the dtype of its inputs,
;;;; and every loss is differentiable with respect to the z-states.

(module nanograd-self-supervised-losses
  (consistency-loss
   weighted-consistency-loss
   reconstruction-loss
   predictive-loss
   contrastive-z-loss
   information-bottleneck-loss
   diversity-loss
   smoothness-loss
   combined-self-supervised-loss
   mean-squared-distance
   l2-distance)

(import scheme)
(import (chicken base))
(import (chicken module))
(import (srfi 1))
(import (srfi 4))
(import yasos)
(import nanograd-autograd)
(import (only nanograd-layer layer? forward))

;;; ============================================================================
;;; Tensor Helpers
;;; ============================================================================

(define (make-dtype-vector dtype n value)
  "Return a new numeric vector of DTYPE ('f32 or 'f64) with N copies of VALUE."
  (case dtype
    ((f32) (make-f32vector n value))
    ((f64) (make-f64vector n value))
    (else (error 'self-supervised-losses "unsupported dtype" dtype))))

(define (dtype-vector-ref dtype data i)
  "Return element I of the numeric vector DATA of DTYPE."
  (case dtype
    ((f32) (f32vector-ref data i))
    ((f64) (f64vector-ref data i))
    (else (error 'self-supervised-losses "unsupported dtype" dtype))))

(define (constant-like tensor value)
  "Return a shape-(1) constant tensor holding VALUE, with the dtype of TENSOR.
   The result does not take part in gradient computation."
  (let ((dtype (tensor-dtype tensor)))
    (make-base-tensor (make-dtype-vector dtype 1 (exact->inexact value))
                      '(1) dtype #f)))

(define (zero-loss-like z-history)
  "Return a shape-(1) zero constant whose dtype matches the first tensor
   of Z-HISTORY, or f32 when Z-HISTORY is empty."
  (if (null? z-history)
      (make-base-tensor (make-f32vector 1 0.0) '(1) 'f32 #f)
      (constant-like (car z-history) 0.0)))

(define (make-tensor-like tensor value)
  "Return a constant tensor with the shape and dtype of TENSOR, filled with VALUE."
  (let* ((shape (tensor-shape tensor))
         (dtype (tensor-dtype tensor)))
    (make-base-tensor (make-dtype-vector dtype (apply * shape)
                                         (exact->inexact value))
                      shape dtype #f)))

(define (apply-net net z)
  "Apply NET to Z. NET may be a nanograd layer, called through `forward',
   or a plain procedure of one tensor argument."
  (if (layer? net)
      (forward net z)
      (net z)))

(define sqrt-epsilon 1e-12)

(define (sqrt-op tensor)
  "Element-wise square root with gradient.

   Computes sqrt(x + eps) for a small eps, so that the derivative
   1 / (2 sqrt(x + eps)) stays finite when x is zero, as it is for the
   distance between two identical states."
  (let* ((dtype (tensor-dtype tensor))
         (data (tensor-data tensor))
         (shape (tensor-shape tensor))
         (n (apply * shape))
         (result-data (make-dtype-vector dtype n 0.0))
         (requires-grad? (tensor-requires-grad? tensor))
         (set-elt! (if (eq? dtype 'f32) f32vector-set! f64vector-set!)))
    (do ((i 0 (+ i 1))) ((= i n))
      (set-elt! result-data i
                (sqrt (+ (dtype-vector-ref dtype data i) sqrt-epsilon))))
    (let ((result (make-base-tensor result-data shape dtype requires-grad?)))
      (when requires-grad?
        (set-backward-fn!
         result
         (lambda ()
           (let ((grad-out (tensor-grad result))
                 (grad-in (make-dtype-vector dtype n 0.0)))
             (do ((i 0 (+ i 1))) ((= i n))
               (set-elt! grad-in i
                         (/ (dtype-vector-ref dtype grad-out i)
                            (* 2.0 (dtype-vector-ref dtype result-data i)))))
             (add-to-grad! tensor grad-in)))
         (list tensor)))
      result)))

(define (squared-norm tensor)
  "Return the sum of squares of all elements of TENSOR as a shape-(1) tensor."
  (let ((flat (flatten-tensor tensor)))
    (dot-op flat flat)))

(define (mean-squared-distance a b)
  "Mean squared difference between tensors A and B of equal shape:
   (1/n) sum_i (a_i - b_i)^2, returned as a shape-(1) tensor.

   Unlike `mse-loss', there is no factor 1/2."
  (let ((n (apply * (tensor-shape a))))
    (scale-op (squared-norm (sub a b)) (/ 1.0 (exact->inexact n)))))

(define (l2-distance a b)
  "Euclidean distance ||a - b|| between tensors A and B of equal shape,
   returned as a shape-(1) tensor."
  (sqrt-op (squared-norm (sub a b))))

(define (hinge margin distance)
  "Return max(0, MARGIN - DISTANCE) as a shape-(1) tensor.
   MARGIN is a number; DISTANCE is a shape-(1) tensor."
  (relu (sub (constant-like distance margin) distance)))

;;; ============================================================================
;;; Consistency Loss
;;; ============================================================================

(define (consistency-loss z-history #!key (distance-fn mean-squared-distance))
  "Self-supervised loss: adjacent z-states should be similar.
   Encourages smooth, incremental refinement rather than erratic jumps.

   Args:
     z-history: List of z tensors (reasoning states)
     distance-fn: Function to compute distance (default: mean-squared-distance)

   Returns:
     Scalar tensor: the sum of distances between adjacent states;
     zero when there are fewer than two states.

   Intuition: Each reasoning step should make small, meaningful changes.
   Large jumps suggest unstable or inefficient reasoning. This is like
   a temporal smoothness prior on the reasoning trajectory.

   Example:
     (define loss (consistency-loss z-history))
   "
  (if (< (length z-history) 2)
      (zero-loss-like z-history)
      (let loop ((z-curr-list z-history)
                 (z-next-list (cdr z-history))
                 (acc (zero-loss-like z-history)))
        (if (null? z-next-list)
            acc
            (loop (cdr z-curr-list)
                  (cdr z-next-list)
                  (add acc (distance-fn (car z-curr-list)
                                        (car z-next-list))))))))

(define (weighted-consistency-loss z-history #!key (weight-fn #f))
  "Weighted consistency loss where later steps can be weighted differently.

   Args:
     z-history: List of z tensors
     weight-fn: Function (step-index total-steps) -> weight, where
                step-index 0 is the transition from the first to the
                second state. Default: uniform weighting

   Returns:
     Scalar tensor: sum over adjacent pairs of weight times the mean
     squared distance between them.

   Example:
     ;; Weight later steps more heavily
     (define (late-weight i n) (/ (+ i 1.0) n))
     (weighted-consistency-loss z-hist weight-fn: late-weight)
   "
  (if (< (length z-history) 2)
      (zero-loss-like z-history)
      (let ((n (length z-history))
            (weight-func (or weight-fn (lambda (i n) 1.0))))
        (let loop ((i 0)
                   (z-curr-list z-history)
                   (z-next-list (cdr z-history))
                   (acc (zero-loss-like z-history)))
          (if (null? z-next-list)
              acc
              (let ((dist (mean-squared-distance (car z-curr-list)
                                                 (car z-next-list))))
                (loop (+ i 1)
                      (cdr z-curr-list)
                      (cdr z-next-list)
                      (add acc (scale-op dist (exact->inexact
                                               (weight-func i n)))))))))))

;;; ============================================================================
;;; Reconstruction Loss
;;; ============================================================================

(define (reconstruction-loss z x decoder-net #!key (loss-fn mean-squared-distance))
  "Self-supervised loss: z should encode enough information to reconstruct x.

   Args:
     z: Reasoning state tensor (typically the final z)
     x: Input tensor
     decoder-net: Layer or procedure that maps z -> x
     loss-fn: Loss function for reconstruction (default: mean-squared-distance)

   Returns:
     Scalar tensor representing reconstruction error

   Intuition: If z contains useful reasoning about the problem, it should
   retain enough information to reconstruct the input. This prevents z from
   'forgetting' the problem context during recursive refinement.
   Think of this as an autoencoder objective: z is the latent encoding.

   Example:
     (define loss (reconstruction-loss z x decoder))
   "
  (loss-fn (apply-net decoder-net z) x))

;;; ============================================================================
;;; Predictive Coding Loss
;;; ============================================================================

(define (predictive-loss z-history predictor-net #!key (loss-fn mean-squared-distance))
  "Self-supervised loss: z_i should predict z_{i+1}.
   Encourages a predictable, structured reasoning trajectory.

   Args:
     z-history: List of z tensors
     predictor-net: Layer or procedure that maps z_t -> z_{t+1}
     loss-fn: Loss function for prediction (default: mean-squared-distance)

   Returns:
     Scalar tensor: the summed prediction error over adjacent pairs;
     zero when there are fewer than two states.

   Example:
     (define loss (predictive-loss z-history predictor))
   "
  (if (< (length z-history) 2)
      (zero-loss-like z-history)
      (let loop ((z-curr-list z-history)
                 (z-next-list (cdr z-history))
                 (acc (zero-loss-like z-history)))
        (if (null? z-next-list)
            acc
            (let ((z-pred (apply-net predictor-net (car z-curr-list))))
              (loop (cdr z-curr-list)
                    (cdr z-next-list)
                    (add acc (loss-fn z-pred (car z-next-list)))))))))

;;; ============================================================================
;;; Contrastive Loss for Reasoning Paths
;;; ============================================================================

(define (contrastive-z-loss z-correct z-incorrect margin #!key (use-squared? #t))
  "Self-supervised loss: reasoning for correct answers should differ
   from reasoning for incorrect answers.

   Loss = max(0, margin - ||z_correct - z_incorrect||), squared when
   use-squared? is true.

   Args:
     z-correct: Reasoning state for correct prediction
     z-incorrect: Reasoning state for incorrect prediction
     margin: Minimum desired distance between states
     use-squared?: If #t, use squared hinge loss (smoother)

   Returns:
     Scalar tensor representing contrastive loss

   Example:
     (define loss (contrastive-z-loss z-correct z-incorrect 1.0))
   "
  (let ((h (hinge margin (l2-distance z-correct z-incorrect))))
    (if use-squared?
        (mul h h)
        h)))

;;; ============================================================================
;;; Information Bottleneck Loss
;;; ============================================================================

(define (information-bottleneck-loss z beta #!key (use-variance? #t))
  "Self-supervised loss: encourage z to be compact.

   Args:
     z: Reasoning state tensor
     beta: Regularization strength (typically 0.01 - 0.1)
     use-variance?: If #t (default), the penalty is beta times the
                    variance of the elements of z, (1/n) sum (z_i - m)^2
                    with m their mean. If #f, it is beta times the
                    squared L2 norm of z.

   Returns:
     Scalar tensor representing bottleneck penalty

   Example:
     (define loss (information-bottleneck-loss z 0.05))
   "
  (if use-variance?
      ;; The mean m is subtracted as a constant. This gives the exact
      ;; gradient 2 (z_i - m) / n: the path through m contributes
      ;; -2/n^2 sum_j (z_j - m) = 0.
      (let* ((dtype (tensor-dtype z))
             (data (tensor-data z))
             (n (apply * (tensor-shape z)))
             (m (/ (let loop ((i 0) (s 0.0))
                     (if (= i n) s
                         (loop (+ i 1) (+ s (dtype-vector-ref dtype data i)))))
                   (exact->inexact n)))
             (z-centered (sub z (make-tensor-like z m)))
             (variance (scale-op (squared-norm z-centered)
                                 (/ 1.0 (exact->inexact n)))))
        (scale-op variance (exact->inexact beta)))
      (scale-op (squared-norm z) (exact->inexact beta))))

;;; ============================================================================
;;; Diversity Loss
;;; ============================================================================

(define (diversity-loss z-history #!key (min-distance 0.1))
  "Self-supervised loss: encourage diverse reasoning states.
   Prevents collapse to a single attractor.

   Loss = sum over all pairs i < j of max(0, min_distance - ||z_i - z_j||)

   Args:
     z-history: List of z tensors
     min-distance: Minimum desired distance between any two states

   Returns:
     Scalar tensor representing diversity penalty; zero when there are
     fewer than two states.

   Example:
     (define loss (diversity-loss z-history min-distance: 0.2))
   "
  (if (< (length z-history) 2)
      (zero-loss-like z-history)
      (let loop-i ((i-list z-history)
                   (acc (zero-loss-like z-history)))
        (if (null? (cdr i-list))
            acc
            (let ((z-i (car i-list)))
              (let loop-j ((j-list (cdr i-list))
                           (acc-j acc))
                (if (null? j-list)
                    (loop-i (cdr i-list) acc-j)
                    (loop-j (cdr j-list)
                            (add acc-j
                                 (hinge min-distance
                                        (l2-distance z-i (car j-list))))))))))))

;;; ============================================================================
;;; Smoothness Loss (Temporal Derivative)
;;; ============================================================================

(define (smoothness-loss z-history)
  "Self-supervised loss: penalize large second differences.
   Encourages smooth, continuous changes rather than oscillations.

   Loss = sum_i mean((z_{i+1} - 2 z_i + z_{i-1})^2)

   Args:
     z-history: List of z tensors

   Returns:
     Scalar tensor representing smoothness penalty; zero when there are
     fewer than three states.

   Example:
     (define loss (smoothness-loss z-history))
   "
  (if (< (length z-history) 3)
      (zero-loss-like z-history)
      (let loop ((z-prev-list z-history)
                 (z-curr-list (cdr z-history))
                 (z-next-list (cddr z-history))
                 (acc (zero-loss-like z-history)))
        (if (null? z-next-list)
            acc
            (let* ((z-prev (car z-prev-list))
                   (z-curr (car z-curr-list))
                   (z-next (car z-next-list))
                   (second-diff (sub (add z-next z-prev) (add z-curr z-curr))))
              (loop (cdr z-prev-list)
                    (cdr z-curr-list)
                    (cdr z-next-list)
                    (add acc (mean-squared-distance
                              second-diff
                              (make-tensor-like second-diff 0.0)))))))))

;;; ============================================================================
;;; Combined Self-Supervised Loss
;;; ============================================================================

(define (combined-self-supervised-loss z-history z-final x
                                       #!key
                                       ;; Networks
                                       (decoder-net #f)
                                       (predictor-net #f)
                                       ;; Loss weights
                                       (lambda-consistency 1.0)
                                       (lambda-reconstruction 0.0)
                                       (lambda-predictive 0.0)
                                       (lambda-bottleneck 0.0)
                                       (lambda-diversity 0.0)
                                       (lambda-smoothness 0.0))
  "Combine several self-supervised losses with weights.

   Args:
     z-history: List of z tensors from recursive forward pass
     z-final: Final z state
     x: Input tensor
     decoder-net: Optional decoder for reconstruction loss
     predictor-net: Optional predictor for predictive loss
     lambda-*: Weights for each loss component; a component with weight
               0 (or without its network) contributes zero. The
               bottleneck weight is passed as beta.

   Returns:
     (values total-loss loss-components)
     where loss-components is an alist of the weighted individual losses
     with keys consistency, reconstruction, predictive, bottleneck,
     diversity, smoothness and total.

   Example:
     (let-values (((loss components)
                   (combined-self-supervised-loss z-hist z-final x
                     decoder-net: decoder
                     lambda-consistency: 1.0
                     lambda-reconstruction: 0.5)))
       (backward! loss))
   "
  (define (zero) (constant-like z-final 0.0))

  (define (weighted lam thunk)
    (if (> lam 0.0)
        (scale-op (thunk) (exact->inexact lam))
        (zero)))

  (define consistency-loss-val
    (weighted lambda-consistency
              (lambda () (consistency-loss z-history))))

  (define reconstruction-loss-val
    (if decoder-net
        (weighted lambda-reconstruction
                  (lambda () (reconstruction-loss z-final x decoder-net)))
        (zero)))

  (define predictive-loss-val
    (if predictor-net
        (weighted lambda-predictive
                  (lambda () (predictive-loss z-history predictor-net)))
        (zero)))

  (define bottleneck-loss-val
    (if (> lambda-bottleneck 0.0)
        (information-bottleneck-loss z-final lambda-bottleneck)
        (zero)))

  (define diversity-loss-val
    (weighted lambda-diversity
              (lambda () (diversity-loss z-history))))

  (define smoothness-loss-val
    (weighted lambda-smoothness
              (lambda () (smoothness-loss z-history))))

  (define total-loss
    (fold (lambda (l acc) (add acc l))
          consistency-loss-val
          (list reconstruction-loss-val
                predictive-loss-val
                bottleneck-loss-val
                diversity-loss-val
                smoothness-loss-val)))

  (values total-loss
          `((consistency . ,consistency-loss-val)
            (reconstruction . ,reconstruction-loss-val)
            (predictive . ,predictive-loss-val)
            (bottleneck . ,bottleneck-loss-val)
            (diversity . ,diversity-loss-val)
            (smoothness . ,smoothness-loss-val)
            (total . ,total-loss))))

) ;; end module

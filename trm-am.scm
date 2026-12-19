;;;; trm-am.scm - compiled supervision steps of the Tiny Recursive Model
;;;
;;; The model of nanograd-trm computes with whatever tensors it is
;;; given.  On the lazy tensors of nanograd-array-morphisms its embedding,
;;; recursion network and heads build an array-morphisms graph, and the
;;; detached latent recursions of the deep recursion become stop-gradient
;;; in that graph.  This module compiles that graph (make-am-function)
;;; into two functions of a model:
;;;
;;;   the training function: one supervision step of deep supervision,
;;;     from the token ids and the states (y, z) of a batch to the loss,
;;;     its parts, the logits, the halting logits and the next states,
;;;     with the gradients of the loss with respect to the parameters;
;;;   the evaluation function: one deep recursion without gradients,
;;;     from the token ids and the states to the logits, the halting
;;;     logits and the next states.
;;;
;;; Both take the variable tree as an argument, so the model's own
;;; variables and the EMA parameters run the same compiled program, and
;;; the values of the parameters are read on every call.  A function
;;; keeps one compiled specialization per batch size.  Training batches
;;; therefore run padded to a few sizes: rows past the batch carry zero
;;; weight in both losses, so they change neither the loss nor the
;;; gradients.
;;;
;;; The loss is the one of the strict trainer (nanograd-trm-train):
;;;   CE + halt-loss-weight BCE
;;;      + lambda-consistency consistency + lambda-smoothness smoothness,
;;; with the cross-entropy (softmax or stablemax) summed over the rows of
;;; the (B L, V) logits with row weight w / (sum of the problem's
;;; weights * B), and the binary cross-entropy of the halting logit
;;; averaged over the B problems.  The consistency and smoothness terms
;;; act on the n latent states of the live recursion, which stay inside
;;; the program; each of their mean squared distances is a mean over the
;;; problems of the batch, so the padding rows do not count.  The halting target of a problem is computed in the
;;; program: 1 when at every counted position the target token has the
;;; largest logit (a tie counts as correct), else 0, without gradient.

(module nanograd-trm-am
  (
   make-trm-train-function
   make-trm-eval-function
   trm-am-eval-function
   trm-am-train-step
   trm-am-train-bindings
   trm-am-deep-recursion
   trm-am-bucket-size
   )

  (import
   scheme
   (chicken base)
   (chicken format)
   (srfi 1)
   (srfi 4)
   yasos
   nanograd-autograd
   nanograd-spec
   (only array-morphisms-core morph-from-list morph-shape morph-dtype)
   (only array-morphisms-basic-ops morph< morph-cast)
   (prefix array-morphisms-grad am:)
   (only nanograd-array-morphisms make-am-function am-function-call get-or-make-lazy
         lazy-tensor-morph-variable am-cross-entropy-loss am-stablemax-cross-entropy-loss
         am-binary-cross-entropy-with-logits am-argmax-correct)
   (only array-morphisms-device-array device-array? device-array-shape)
   nanograd-trm
   )

  ;;; ==================================================================
  ;;; Helpers
  ;;; ==================================================================

  (define (arg args name) (cdr (assq name args)))

  (define (mv t) (lazy-tensor-morph-variable t))

  (define (var-shape v) (vector->list (morph-shape (am:var-value v))))
  (define (var-dtype v) (morph-dtype (am:var-value v)))

  (define (scalar x dtype)
    (am:make-var (morph-from-list (list (exact->inexact x)) '(1) dtype) #f))

  (define (dtype-vector dtype xs)
    (let ((xs (map exact->inexact xs)))
      (case dtype
        ((f32) (list->f32vector xs))
        ((f64) (list->f64vector xs)))))

  (define (constant dtype xs shape)
    (make-base-tensor (dtype-vector dtype xs) shape dtype #f))

  (define (padded-rows t rows)
    "The tensor T, whose first axis runs over problems, with zero rows
     appended up to ROWS problems; T itself when it has ROWS already."
    (let* ((shape (tensor-shape t))
           (n (car shape)))
      (if (= n rows)
          t
          (let* ((dtype (tensor-dtype t))
                 (size (apply * (cdr shape)))
                 (src (tensor-data t))
                 (out (case dtype
                        ((f32) (make-f32vector (* rows size) 0.0))
                        ((f64) (make-f64vector (* rows size) 0.0)))))
            (do ((i 0 (+ i 1))) ((= i (* n size)))
              (case dtype
                ((f32) (f32vector-set! out i (f32vector-ref src i)))
                ((f64) (f64vector-set! out i (f64vector-ref src i)))))
            (make-base-tensor out (cons rows (cdr shape)) dtype #f)))))

  (define (trm-am-bucket-size n largest)
    "The batch size a batch of N problems runs at: the smallest power of
     two not below N, but not above LARGEST (at least N)."
    (let loop ((b 1))
      (if (>= b n) (max n (min b largest)) (loop (* 2 b)))))

  ;;; ==================================================================
  ;;; Compiled functions
  ;;; ==================================================================

  ;; The mean over the valid problems of the mean square of the entries
  ;; of the variable D (B, L, D): sum_b valid_b sum (d_b^2) / (sum_b
  ;; valid_b * L * D), 0 when no problem is valid.
  (define (valid-mean-square d valid)
    (let* ((shape (var-shape d))
           (dtype (var-dtype d))
           (per-problem (am:var-sum (am:var* d d) '(1 2))))
      (am:var/ (am:var-sum (am:var* valid per-problem))
               (am:var+ (am:var* (am:var-sum valid) (scalar (* (cadr shape) (caddr shape)) dtype))
                        (scalar 1e-30 dtype)))))

  ;; The consistency and smoothness terms of the latent states HISTORY
  ;; (variables, oldest first), as in nanograd-self-supervised-losses:
  ;; sums over adjacent pairs and triples of mean squared distances.
  (define (history-consistency history valid)
    (fold (lambda (a b acc) (am:var+ acc (valid-mean-square (am:var- a b) valid)))
          (scalar 0.0 (var-dtype (car history)))
          (drop-right history 1) (cdr history)))

  (define (history-smoothness history valid)
    (if (< (length history) 3)
        (scalar 0.0 (var-dtype (car history)))
        (fold (lambda (a b c acc)
                (am:var+ acc (valid-mean-square (am:var- (am:var+ c a) (am:var+ b b)) valid)))
              (scalar 0.0 (var-dtype (car history)))
              (drop-right history 2) (drop-right (cdr history) 1) (cddr history))))

  (define (make-trm-train-function model #!key (halt-loss-weight 1.0) (cross-entropy 'softmax)
                                   (lambda-consistency 0.0) (lambda-smoothness 0.0)
                                   (donate '()))
    "The compiled supervision step of MODEL (see the module comment).
     Arguments: vars, the variable tree; tokens (B, L), the token ids;
     y and z (B, L, D); targets (B L), the target token ids; row-weights
     (B L), the weight of each position in the cross-entropy; counted
     (B L), 1 at the positions that count for the halting target; valid
     (B), the weight of each problem in the halting loss, 1 for the
     problems of the batch and 0 for padding rows.  Outputs: loss, ce,
     halt-loss, consistency, smoothness, logits (B, L, V), q (B), y and z
     (the next states) and solved (B), the halting targets.  The gradient
     is taken with respect to the parameters in vars.

     CROSS-ENTROPY is 'softmax or 'stablemax.  The weights of the loss
     terms are part of the program; the consistency and smoothness terms
     enter it only when their weight is positive (their outputs are 0
     otherwise).

     DONATE lists pairs (output . argument), as for make-am-function, such
     as ((y . y) (z . z)): on bindings placed on a device, the next states
     may then be written over the device arrays of the current ones."
    (unless (memq cross-entropy '(softmax stablemax))
      (error 'make-trm-train-function "cross-entropy must be softmax or stablemax"
             cross-entropy))
    (let* ((config (trm-config model))
           (dtype (trm-config-dtype config))
           (L (trm-config-seq-len config))
           (V (trm-config-vocab-size config))
           (history? (or (> lambda-consistency 0) (> lambda-smoothness 0)))
           (ce-loss (case cross-entropy
                      ((softmax) am-cross-entropy-loss)
                      ((stablemax) am-stablemax-cross-entropy-loss))))
      (make-am-function
       (lambda (args)
         (let* ((vars (arg args 'vars))
                (tokens (arg args 'tokens))
                (B (car (tensor-shape tokens)))
                (x (trm-embed model tokens vars: vars)))
           (let-values (((y z logits q history)
                         (if history?
                             (trm-deep-recursion/history model x (arg args 'y) (arg args 'z)
                                                         vars: vars)
                             (let-values (((y z logits q)
                                           (trm-deep-recursion model x (arg args 'y) (arg args 'z)
                                                               vars: vars)))
                               (values y z logits q '())))))
             (let* ((rows (reshape logits (list (* B L) V)))
                    (ce (ce-loss rows (arg args 'targets)
                                 weights: (arg args 'row-weights)
                                 reduction: 'sum))
                    (correct (mv (am-argmax-correct rows (arg args 'targets))))
                    (counted (am:var-stop-gradient (mv (arg args 'counted))))
                    ;; counted positions predicted wrong, per problem
                    (wrong (am:var-sum (am:var-reshape (am:var* counted (am:var- (scalar 1.0 dtype) correct))
                                                       (list B L))
                                       '(1)))
                    (solved (get-or-make-lazy
                             (am:make-var (morph-cast (morph< (am:var-value wrong)
                                                              (morph-from-list '(0.5) '(1) dtype))
                                                      dtype)
                                          #f)))
                    (halt (am-binary-cross-entropy-with-logits q solved weights: (arg args 'valid)))
                    (valid (am:var-stop-gradient (mv (arg args 'valid))))
                    (states (map mv history))
                    (consistency (if (> lambda-consistency 0)
                                     (history-consistency states valid)
                                     (scalar 0.0 dtype)))
                    (smoothness (if (> lambda-smoothness 0)
                                    (history-smoothness states valid)
                                    (scalar 0.0 dtype)))
                    (loss (fold (lambda (weight term acc)
                                  (if (> weight 0)
                                      (am:var+ acc (am:var* (scalar weight dtype) term))
                                      acc))
                                (am:var+ (mv ce) (am:var* (scalar halt-loss-weight dtype) (mv halt)))
                                (list lambda-consistency lambda-smoothness)
                                (list consistency smoothness))))
               `((loss . ,loss) (ce . ,ce) (halt-loss . ,halt)
                 (consistency . ,consistency) (smoothness . ,smoothness)
                 (logits . ,logits) (q . ,q) (y . ,y) (z . ,z) (solved . ,solved))))))
       wrt: '(vars) scalar-output: 'loss name: 'trm-train-step donate: donate)))

  (define (make-trm-eval-function model)
    "The compiled deep recursion of MODEL without gradients.  Arguments:
     vars, tokens (B, L), y and z (B, L, D).  Outputs: logits (B, L, V),
     q (B), and the next states y and z."
    (make-am-function
     (lambda (args)
       (let* ((vars (arg args 'vars))
              (x (trm-embed model (arg args 'tokens) vars: vars)))
         (let-values (((y z logits q) (trm-deep-recursion model x (arg args 'y) (arg args 'z)
                                                          vars: vars)))
           `((logits . ,logits) (q . ,q) (y . ,y) (z . ,z)))))
     name: 'trm-eval))

  ;; The evaluation functions made so far, by model.
  (define eval-functions '())

  (define (trm-am-eval-function model)
    "The evaluation function of MODEL, made on first use and kept, so that
     later evaluations of the same model reuse its compiled
     specializations."
    (cond ((assq model eval-functions) => cdr)
          (else (let ((f (make-trm-eval-function model)))
                  (set! eval-functions (cons (cons model f) eval-functions))
                  f))))

  ;;; ==================================================================
  ;;; Calls
  ;;; ==================================================================

  (define (token-tensor dtype token-lists rows)
    "The token ids TOKEN-LISTS, a list of equally long lists, as a (ROWS,
     L) tensor, padded with rows of zeros."
    (let ((L (length (car token-lists))))
      (constant dtype
                (append (concatenate token-lists)
                        (make-list (* (- rows (length token-lists)) L) 0))
                (list rows L))))

  (define (padded-state who name s rows)
    "The state S, a strict (B, L, D) tensor padded with zero rows up to
     ROWS problems, or a device array of ROWS problems, kept as it is."
    (if (device-array? s)
        (if (= (car (device-array-shape s)) rows)
            s
            (error who (sprintf "the device array ~a has ~a rows; the batch runs at ~a"
                                name (car (device-array-shape s)) rows)))
        (padded-rows s rows)))

  (define (trm-am-train-bindings model token-lists y z target-lists weight-lists
                                 #!key (largest #f))
    "The bindings of the training function of MODEL for one supervision
     step of B problems, padded to (trm-am-bucket-size B LARGEST) rows,
     LARGEST defaulting to B: vars, the model's variable tree; tokens,
     targets, row-weights, counted and valid, from TOKEN-LISTS and
     TARGET-LISTS (lists of B lists of L token ids) and WEIGHT-LISTS (B
     lists of L position weights); and the states Y and Z.  A strict
     state of B problems is padded with zero rows; a device array, such as
     the donated state of the previous call, must have the padded number
     of rows already and is bound as it is.  Padding rows carry zero
     weight, so they change neither the loss nor the gradients."
    (let* ((config (trm-config model))
           (dtype (trm-config-dtype config))
           (L (trm-config-seq-len config))
           (B (length token-lists))
           (rows (trm-am-bucket-size B (or largest B)))
           (pad (lambda (xs fill) (append xs (make-list (* (- rows B) L) fill))))
           (row-weights
            (append-map (lambda (w)
                          (let ((total (apply + w)))
                            (map (lambda (wi) (if (zero? total) 0.0 (/ wi (* total B)))) w)))
                        weight-lists))
           (counted (append-map (lambda (w) (map (lambda (wi) (if (> wi 0) 1 0)) w)) weight-lists)))
      `((vars . ,(trm-vars model))
        (tokens . ,(token-tensor dtype token-lists rows))
        (y . ,(padded-state 'trm-am-train-bindings 'y y rows))
        (z . ,(padded-state 'trm-am-train-bindings 'z z rows))
        (targets . ,(constant dtype (pad (concatenate target-lists) 0) (list (* rows L))))
        (row-weights . ,(constant dtype (pad row-weights 0.0) (list (* rows L))))
        (counted . ,(constant dtype (pad counted 0) (list (* rows L))))
        (valid . ,(constant dtype (append (make-list B 1) (make-list (- rows B) 0))
                            (list rows))))))

  (define (trm-am-train-step f model token-lists target-lists weight-lists y z
                             #!key (largest #f))
    "Runs the training function F of MODEL on one supervision step of B
     problems: TOKEN-LISTS and TARGET-LISTS, lists of B lists of L token
     ids; WEIGHT-LISTS, B lists of L position weights; Y and Z, strict
     (B, L, D) states.  The batch runs padded to (trm-am-bucket-size B
     LARGEST), LARGEST defaulting to B (see trm-am-train-bindings).  The
     gradients are written into the gradient vectors of the model's
     parameters.  Returns an association list of strict tensors: loss,
     ce, halt-loss, consistency, smoothness (shape (1)), and logits
     (B, L, V), q (B), y and z (B, L, D) and solved (B), without the padding
     rows; these are copies, safe to keep across calls."
    (let ((B (length token-lists))
          (bindings (trm-am-train-bindings model token-lists y z target-lists weight-lists
                                           largest: largest)))
      (let-values (((outs grads) (am-function-call f bindings install-grads?: #t)))
        (map (lambda (name)
               (let ((t (arg outs name)))
                 (cons name (if (memq name '(loss ce halt-loss consistency smoothness))
                                (copy-rows t #f)
                                (copy-rows t B)))))
             '(loss ce halt-loss consistency smoothness logits q y z solved)))))

  (define (copy-rows t n)
    "The first N entries along the first axis of the strict tensor T, in
     a fresh tensor without gradients; with N #f, all of T, of shape (1)
     when T is a scalar of shape ()."
    (let* ((shape (cond ((not n) (if (null? (tensor-shape t)) '(1) (tensor-shape t)))
                        (else (cons n (cdr (tensor-shape t))))))
           (dtype (tensor-dtype t))
           (size (apply * shape))
           (src (tensor-data t))
           (out (case dtype
                  ((f32) (make-f32vector size))
                  ((f64) (make-f64vector size)))))
      (do ((i 0 (+ i 1))) ((= i size))
        (case dtype
          ((f32) (f32vector-set! out i (f32vector-ref src i)))
          ((f64) (f64vector-set! out i (f64vector-ref src i)))))
      (make-base-tensor out shape dtype #f)))

  (define (trm-am-deep-recursion f vars token-lists y z)
    "Runs the evaluation function F (from make-trm-eval-function) with the
     variables VARS on the problems TOKEN-LISTS (lists of L token ids) and
     the strict states Y and Z (B, L, D).  Returns four values, fresh
     strict tensors: the next y and z, the logits (B, L, V) and the
     halting logits (B)."
    (let* ((dtype (tensor-dtype y))
           (B (length token-lists)))
      (let-values (((outs grads)
                    (am-function-call f `((vars . ,vars)
                                          (tokens . ,(token-tensor dtype token-lists B))
                                          (y . ,y) (z . ,z))
                                      copy?: #t)))
        (values (arg outs 'y) (arg outs 'z) (arg outs 'logits) (arg outs 'q)))))

) ;; end module

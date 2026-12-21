;;;; test-trm-am.scm
;;;;
;;;; Tests for the compiled supervision steps of nanograd-trm-am and the
;;;; am backend of the trainer and the evaluator: one supervision step
;;;; against the strict loss and gradients (padded and not, MLP-Mixer
;;;; and attention networks, f64), with stablemax cross-entropy and the
;;;; consistency and smoothness terms, whole batches trained with each
;;;; backend from the same model, evaluation with each backend, and the
;;;; settings the am backend refuses.

(import scheme
        (chicken base)
        (chicken condition)
        (chicken file)
        (chicken format)
        (srfi 1)
        (srfi 4)
        test
        yasos
        nanograd-autograd
        nanograd-spec
        (only nanograd-self-supervised-losses consistency-loss smoothness-loss)
        nanograd-trm
        nanograd-trm-am
        nanograd-trm-train
        (only nanograd-array-morphisms am-function-stats am-function-plan-summary)
        (only array-morphisms-ssa segop-fusion)
        (only array-morphisms-function dry-trace))

;;; ==================================================================
;;; Helpers
;;; ==================================================================

(define V 5)
(define L 4)

(define (make-config #!key (network 'mixer) (n-sup 3) (n 2))
  (make-trm-config V L hidden-dim: 8 n-layers: 2 n: n T: 2 n-sup: n-sup
                   network: network dtype: 'f64 n-heads: 2 expansion: 2 multiple-of: 4))

(define (make-model seed #!key (network 'mixer) (n-sup 3) (n 2))
  (make-trm (make-config network: network n-sup: n-sup n: n) rng: (make-rng seed)))

(define (values-of t) (f64vector->list (tensor-data t)))

(define (close? a b #!optional (tol 1e-10))
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

(define (field alist key) (cdr (assq key alist)))

;; Problems: input tokens, targets and position weights.
(define problems
  (list (list '(1 2 0 4) '(1 2 3 4) '(1 1 1 1))
        (list '(0 3 2 1) '(4 3 2 1) '(1 1 0 1))
        (list '(2 0 4 3) '(2 1 4 3) '(1 1 1 1))))

(define examples
  (map (lambda (p) (make-trm-example (car p) (cadr p) mask: (caddr p))) problems))

(define (constant xs shape)
  (make-base-tensor (list->f64vector (map exact->inexact xs)) shape 'f64 #f))

;; The most likely token per row of the (B L, V) data, ties to the
;; smaller id.
(define (argmax-rows data rows)
  (list-tabulate rows
                 (lambda (r)
                   (let loop ((v 1) (best 0))
                     (cond ((= v V) best)
                           ((> (f64vector-ref data (+ (* r V) v)) (f64vector-ref data (+ (* r V) best)))
                            (loop (+ v 1) v))
                           (else (loop (+ v 1) best)))))))

;; The strict supervision step of the trainer, written out: the loss
;; CE (row weights, sum) + BCE (halting target, mean)
;; + LAMBDA-CONSISTENCY consistency + LAMBDA-SMOOTHNESS smoothness and its
;; gradients in the model's parameters.  CROSS-ENTROPY is softmax or
;; stablemax.  Returns the loss parts, logits, q, y, z.
(define (strict-step model y z #!key (cross-entropy 'softmax)
                     (lambda-consistency 0.0) (lambda-smoothness 0.0))
  (let* ((B (length problems))
         (x (trm-embed model (map car problems))))
    (let-values (((y z logits q history) (trm-deep-recursion/history model x y z)))
      (let* ((rows (reshape logits (list (* B L) V)))
             (targets (concatenate (map cadr problems)))
             (weights (append-map (lambda (p)
                                    (let* ((w (caddr p)) (total (apply + w)))
                                      (map (lambda (wi) (/ wi (* total B))) w)))
                                  problems))
             (target-tensor (constant targets (list (* B L))))
             (mask (list->f64vector (map exact->inexact weights)))
             (ce (case cross-entropy
                   ((softmax) (cross-entropy-loss rows target-tensor from-logits: #t
                                                  reduction: 'sum mask: mask))
                   ((stablemax) (stablemax-cross-entropy-loss rows target-tensor
                                                              reduction: 'sum mask: mask))))
             (predicted (argmax-rows (tensor-data rows) (* B L)))
             (solved (map (lambda (b)
                            (if (every (lambda (l)
                                         (let ((i (+ (* b L) l)))
                                           (or (zero? (list-ref (caddr (list-ref problems b)) l))
                                               (= (list-ref predicted i) (list-ref targets i)))))
                                       (iota L))
                                1 0))
                          (iota B)))
             (halt (binary-cross-entropy-with-logits q (constant solved (list B))))
             (consistency (consistency-loss history))
             (smoothness (smoothness-loss history))
             (loss (add (add ce halt)
                        (add (scale-op consistency lambda-consistency)
                             (scale-op smoothness lambda-smoothness)))))
        (backward! loss)
        `((loss . ,loss) (ce . ,ce) (halt-loss . ,halt)
          (consistency . ,(if (> lambda-consistency 0) consistency (constant '(0) '(1))))
          (smoothness . ,(if (> lambda-smoothness 0) smoothness (constant '(0) '(1))))
          (logits . ,logits) (q . ,q)
          (y . ,y) (z . ,z) (solved . ,(constant solved (list B))))))))

(define (gradients model)
  (map (lambda (t) (f64vector->list (tensor-grad t))) (parameters model)))

;;; ==================================================================
;;; One supervision step against the strict one
;;; ==================================================================

(define (same-step network options label)
  "Checks one supervision step of the training function made with the
   keyword list OPTIONS against the strict step, unpadded and padded."
  (test-group (sprintf "one supervision step, ~a network~a" network label)
    (for-each
     (lambda (largest label)
       (let* ((model (make-model 5 network: network n: 3))
              (f (apply make-trm-train-function model options)))
         (let-values (((y0 z0) (trm-initial-state model batch-size: (length problems))))
           (let* ((strict (apply strict-step model y0 z0 options))
                  (strict-grads (gradients model)))
             (zero-grad-layer! model)
             (let ((am (trm-am-train-step f model (map car problems) (map cadr problems)
                                          (map caddr problems) y0 z0 largest: largest)))
               (for-each
                (lambda (name)
                  (test-assert (sprintf "~a: ~a" label name)
                    (close? (values-of (field am name)) (values-of (field strict name)))))
                '(loss ce halt-loss consistency smoothness logits q y z solved))
               (test-assert (sprintf "~a: every parameter gradient" label)
                 (every close? (gradients model) strict-grads)))))))
     '(#f 8)
     '("3 problems" "3 problems padded to 4"))))

(for-each
 (lambda (network)
   (same-step network '() "")
   (same-step network '(cross-entropy: stablemax) ", stablemax")
   (same-step network '(lambda-consistency: 0.5 lambda-smoothness: 0.25)
              ", consistency and smoothness"))
 '(mixer attention))

(test-group "the z terms are in the loss"
  (let* ((model (make-model 5 n: 3))
         (f (make-trm-train-function model lambda-consistency: 0.5 lambda-smoothness: 0.25)))
    (let-values (((y0 z0) (trm-initial-state model batch-size: (length problems))))
      (let* ((am (trm-am-train-step f model (map car problems) (map cadr problems)
                                    (map caddr problems) y0 z0))
             (v (lambda (k) (car (values-of (field am k))))))
        (test-assert "both terms are positive" (and (> (v 'consistency) 0) (> (v 'smoothness) 0)))
        (test-assert "the loss adds them with their weights"
          (close? (list (v 'loss))
                  (list (+ (v 'ce) (v 'halt-loss) (* 0.5 (v 'consistency)) (* 0.25 (v 'smoothness))))
                  1e-12)))))
  (test-assert "an unknown cross-entropy"
    (raises? (lambda () (make-trm-train-function (make-model 1) cross-entropy: 'sparsemax)))))

(test-group "batch sizes"
  (test "a power of two not below the size" 4 (trm-am-bucket-size 3 32))
  (test "at most the largest size" 20 (trm-am-bucket-size 17 20))
  (test "never below the size" 5 (trm-am-bucket-size 5 4))
  (test "one" 1 (trm-am-bucket-size 1 32)))

;;; ==================================================================
;;; Trainer and evaluator with each backend
;;; ==================================================================

(define (train-both network batches #!key (halt-bias #f) (options '()))
  "Trains two copies of the same model on BATCHES, one per backend, made
   with the trainer keywords OPTIONS, and returns the two trainers and
   their per-batch records."
  (let* ((strict (apply make-trm-trainer (make-model 9 network: network n: 3) learning-rate: 1e-2
                        options))
         (am (apply make-trm-trainer (make-model 9 network: network n: 3) learning-rate: 1e-2
                    backend: 'am options)))
    (when halt-bias
      (for-each (lambda (tr)
                  (f64vector-set! (tensor-data (tree-ref (vars-params (trm-vars (trainer-model tr)))
                                                         '(q-head bias)))
                                  0 halt-bias))
                (list strict am)))
    (let ((rs (map (lambda (b) (trm-train-batch! strict b)) batches))
          (ra (map (lambda (b) (trm-train-batch! am b)) batches)))
      (values strict am rs ra))))

(define (records-agree? rs ra)
  (every (lambda (bs ba)
           (and (= (length bs) (length ba))
                (every (lambda (s a)
                         (and (every (lambda (k) (equal? (field s k) (field a k)))
                                     '(supervision-step active halted halted-solved
                                       cell-accuracy exact-accuracy))
                              (every (lambda (k) (close? (list (field s k)) (list (field a k)) 1e-8))
                                     '(loss ce halt-loss consistency smoothness
                                       grad-norm y-rms z-rms y-change z-change))))
                       bs ba)))
         rs ra))

(for-each
 (lambda (network)
   (test-group (sprintf "trainer, ~a network" network)
     (let-values (((strict am rs ra) (train-both network (list examples (take examples 2) examples))))
       (test "the am backend is a setting" 'am (field (trainer-settings am) 'backend))
       (test "the strict backend is the default" 'strict (field (trainer-settings strict) 'backend))
       (test-assert "every supervision step record agrees" (records-agree? rs ra))
       (test "the same number of optimizer steps" (trainer-step strict) (trainer-step am))
       (test-assert "the parameters after training agree"
         (every (lambda (a b) (close? (values-of a) (values-of b) 1e-8))
                (parameters (trainer-model strict)) (parameters (trainer-model am))))
       (test-assert "and the EMA parameters"
         (every (lambda (a b) (close? (values-of a) (values-of b) 1e-8))
                (tree-leaves (vars-params (trainer-eval-vars strict)))
                (tree-leaves (vars-params (trainer-eval-vars am)))))
       (let ((es (trm-evaluate (trainer-model strict) examples vars: (trainer-eval-vars strict)))
             (ea (trm-evaluate (trainer-model am) examples vars: (trainer-eval-vars am) backend: 'am)))
         (test-assert "evaluation: the halting logits of every step agree"
           (every (lambda (a b) (close? a b 1e-8)) (field es 'halt-logits) (field ea 'halt-logits)))
         (for-each
          (lambda (k)
            (test (sprintf "evaluation: ~a" k) (field es k) (field ea k)))
          '(cell-accuracy exact-accuracy halt-steps step-exact-accuracy step-solved))))))
 '(mixer attention))

(for-each
 (lambda (options label)
   (test-group (sprintf "trainer: problems halting within a batch~a" label)
     ;; A halting bias of +5 makes every problem halt as soon as it has had
     ;; its minimum number of steps, which full exploration draws from 2 ..
     ;; N_sup, so the later steps of the five problems run on fewer of them,
     ;; padded to the next power of two.
     (let* ((five (append examples (take examples 2)))
            (make (lambda (backend)
                    (let ((model (make-model 13 n: 3 n-sup: 4)))
                      (f64vector-set! (tensor-data (tree-ref (vars-params (trm-vars model))
                                                             '(q-head bias)))
                                      0 5.0)
                      (apply make-trm-trainer model learning-rate: 1e-2 halt-exploration: 1.0
                             rng: (make-rng 4) backend: backend options)))))
       (let* ((strict (make 'strict)) (am (make 'am))
              (rs (list (trm-train-batch! strict five)))
              (ra (list (trm-train-batch! am five))))
         (test-assert "fewer problems in later steps"
           (and (> (length (car ra)) 1) (< (field (last (car ra)) 'active) 5)))
         (test-assert "every record agrees" (records-agree? rs ra))
         (test-assert "the parameters agree"
           (every (lambda (a b) (close? (values-of a) (values-of b) 1e-8))
                  (parameters (trainer-model strict)) (parameters (trainer-model am))))))))
 '(() (halt-exploration-rule: per-problem)
   (cross-entropy: stablemax lambda-consistency: 0.5 lambda-smoothness: 0.25))
 '("" ", per-problem exploration" ", stablemax and z terms"))

(test-group "trainer: stablemax and z terms on whole batches"
  (let-values (((strict am rs ra)
                (train-both 'mixer (list examples (take examples 2) examples)
                            options: '(cross-entropy: stablemax
                                       lambda-consistency: 0.5 lambda-smoothness: 0.25))))
    (test-assert "every supervision step record agrees" (records-agree? rs ra))
    (test-assert "the z terms are recorded"
      (every (lambda (r) (> (field r 'consistency) 0)) (car ra)))
    (test-assert "the parameters after training agree"
      (every (lambda (a b) (close? (values-of a) (values-of b) 1e-8))
             (parameters (trainer-model strict)) (parameters (trainer-model am))))))

(test-group "checkpoints keep the backend"
  (let* ((file "test-trm-am-checkpoint.cbor")
         (strict (make-trm-trainer (make-model 3) learning-rate: 1e-2))
         (backend-of (lambda (tr) (field (trainer-settings tr) 'backend))))
    (trm-train-batch! strict examples)
    (save-trm-checkpoint file strict)
    (let-values (((kept extra) (load-trm-checkpoint file))
                 ((switched extra2) (load-trm-checkpoint file overrides: '((backend . am)))))
      (test "loaded with the saved backend" 'strict (backend-of kept))
      (test "an override switches it" 'am (backend-of switched))
      (test "the step count is kept" (trainer-step strict) (trainer-step switched))
      ;; Both continue from the same state, so the next batch agrees.
      (let ((rs (trm-train-batch! kept examples))
            (ra (trm-train-batch! switched examples)))
        (test-assert "the switched trainer continues the same run" (records-agree? (list rs) (list ra))))
      (save-trm-checkpoint file switched)
      (let-values (((reloaded extra3) (load-trm-checkpoint file)))
        (test "a checkpoint of the switched trainer keeps am" 'am (backend-of reloaded))))
    (delete-file* file)))

(test-group "settings the am backend refuses"
  (test-assert "an unknown trainer backend" (raises? (lambda () (make-trm-trainer (make-model 1) backend: 'gpu))))
  (test-assert "an unknown evaluation backend"
    (raises? (lambda () (trm-evaluate (make-model 1) examples backend: 'gpu)))))


;;; ==================================================================
;;; Dry traces
;;; ==================================================================

;; A training function that traces dry (as on a device) has the replay
;; plan and buffer pool of one that traces computing, and their replays
;; give the same values.
(for-each
 (lambda (network)
   (for-each
    (lambda (fusion)
      (test-group (sprintf "dry trace, ~a network, fusion ~a" network fusion)
        (parameterize ((segop-fusion fusion))
          (let* ((model (make-model 5 network: network n: 3))
                 (fc (make-trm-train-function model))
                 (fd (make-trm-train-function model)))
            (let-values (((y0 z0) (trm-initial-state model batch-size: (length problems))))
              (let* ((run (lambda (f)
                            (zero-grad-layer! model)
                            (let ((r (trm-am-train-step f model (map car problems) (map cadr problems)
                                                        (map caddr problems) y0 z0 largest: 8)))
                              (list (map (lambda (p) (values-of (cdr p))) r) (gradients model)))))
                     (c1 (parameterize ((dry-trace #f)) (run fc)))
                     (c2 (parameterize ((dry-trace #f)) (run fc)))
                     (d1 (parameterize ((dry-trace 'always)) (run fd)))
                     (d2 (parameterize ((dry-trace 'always)) (run fd))))
                (test "the second function traced dry"
                      'dry (cdr (assq 'trace (car (am-function-stats fd)))))
                (test-assert "same replay plan, output specs and buffer pool"
                  (equal? (am-function-plan-summary fc) (am-function-plan-summary fd)))
                (test-assert "the replays give the same outputs and gradients"
                  (and (equal? d1 c2) (equal? d2 c2)))
                (test-assert "the computing trace is close to them"
                  (every (lambda (a b) (every close? a b)) c1 c2))))))))
    '(#t all)))
 '(mixer attention))

(test-exit)

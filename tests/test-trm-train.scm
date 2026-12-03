;;;; test-trm-train.scm
;;;;
;;;; Tests for TRM training and evaluation (nanograd-trm-train):
;;;; examples, trainer settings, one training step lowering the loss,
;;;; supervision-step records, the gradient monitor, the learning-rate
;;;; schedule, halting (halted problems leave the batch), the two rules
;;;; of halting exploration, stablemax cross-entropy, the self-supervised
;;;; terms, evaluation, learning a small task, and checkpoints that
;;;; continue training exactly.

(import scheme
        (chicken base)
        (chicken condition)
        (chicken file)
        (chicken format)
        (srfi 1)
        (srfi 4)
        test
        yasos
        (only cbor write-cbor-file read-cbor-file)
        nanograd-autograd
        nanograd-spec
        nanograd-optimizer
        nanograd-ema
        (only nanograd-diagnostics make-gradient-monitor get-gradient-history)
        nanograd-trm
        nanograd-trm-train)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (data->list t)
  (case (tensor-dtype t)
    ((f32) (f32vector->list (tensor-data t)))
    ((f64) (f64vector->list (tensor-data t)))))

(define (params->lists model)
  (map data->list (parameters model)))

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

(define (field record key)
  (cdr (assq key record)))

(define (close? a b tol)
  (< (abs (- a b)) tol))

;; The test configuration: 5 token ids, 4 positions, D = 8, one block,
;; n = 2, T = 2, SwiGLU hidden sizes rounded up to a multiple of 8.
(define V 5)
(define L 4)

(define (make-test-config #!key (n-sup 3) (dtype 'f64) (network 'mixer))
  (make-trm-config V L hidden-dim: 8 n-layers: 1 n: 2 T: 2 n-sup: n-sup
                   network: network dtype: dtype n-heads: 2 multiple-of: 8))

(define (make-test-model #!key (n-sup 3) (dtype 'f64) (seed 7) (network 'mixer))
  (make-trm (make-test-config n-sup: n-sup dtype: dtype network: network)
            rng: (make-rng seed)))

;; Two problems whose answer is the input; the second ignores position 2.
(define batch
  (list (make-trm-example '(1 2 3 4) '(1 2 3 4))
        (make-trm-example '(4 3 2 1) '(4 3 2 1) mask: '(1 1 0 1))))

(define (q-head-tensor model name)
  (tree-ref (vars-params (trm-vars model)) (list 'q-head name)))

(define (set-halt-bias! model value)
  (let ((b (q-head-tensor model 'bias)))
    (case (tensor-dtype b)
      ((f32) (f32vector-set! (tensor-data b) 0 value))
      ((f64) (f64vector-set! (tensor-data b) 0 value)))))

;;; ==================================================================
;;; Examples
;;; ==================================================================

(test-group "Examples"
  (let ((e (make-trm-example '(1 2) '(2 1) mask: '(0 1))))
    (test-assert "trm-example?" (trm-example? e))
    (test "tokens" '(1 2) (trm-example-tokens e))
    (test "targets" '(2 1) (trm-example-targets e))
    (test "mask" '(0 1) (trm-example-mask e))
    (test "no mask by default" #f (trm-example-mask (make-trm-example '(1) '(1)))))
  (test-assert "tokens and targets of different lengths are an error"
               (raises? (lambda () (make-trm-example '(1 2) '(1)))))
  (test-assert "a mask of the wrong length is an error"
               (raises? (lambda () (make-trm-example '(1 2) '(1 2) mask: '(1))))))

;;; ==================================================================
;;; Trainer settings
;;; ==================================================================

(test-group "Trainer Settings"
  (let* ((model (make-test-model))
         (trainer (make-trm-trainer model))
         (settings (trainer-settings trainer)))
    (test-assert "trm-trainer?" (trm-trainer? trainer))
    (test "reference learning rate" 1e-4 (field settings 'learning-rate))
    (test "reference beta2" 0.95 (field settings 'beta2))
    (test "reference weight decay" 1.0 (field settings 'weight-decay))
    (test "reference EMA decay" 0.999 (field settings 'ema-decay))
    (test-assert "the optimizer is AdamW" (adamw? (trainer-optimizer trainer)))
    (test "no steps yet" 0 (trainer-step trainer))
    (test-assert "evaluation uses the EMA parameters"
                 (every (lambda (a b) (not (eq? a b)))
                        (tree-leaves (vars-params (trainer-eval-vars trainer)))
                        (parameters model)))
    (test-assert "the EMA parameters keep the model's names"
                 (equal? (map car (tree-paths (vars-params (trainer-eval-vars trainer))))
                         (map car (tree-paths (vars-params (trm-vars model)))))))
  (let* ((model (make-test-model))
         (trainer (make-trm-trainer model ema-decay: #f)))
    (test "without EMA there is no EMA object" #f (trainer-ema trainer))
    (test-assert "without EMA, evaluation uses the model's variables"
                 (eq? (trainer-eval-vars trainer) (trm-vars model))))
  (test-assert "a trainer needs a TRM model"
               (raises? (lambda () (make-trm-trainer 'model)))))

;;; ==================================================================
;;; Training steps
;;; ==================================================================

(test-group "One Training Step Lowers the Loss"
  (let* ((model (make-test-model n-sup: 1))
         (trainer (make-trm-trainer model learning-rate: 1e-2 weight-decay: 0.0
                                    ema-decay: #f))
         (before (params->lists model))
         (first (car (trm-train-batch! trainer batch)))
         (after (params->lists model))
         (second (car (trm-train-batch! trainer batch))))
    (test-assert "the step changes the parameters" (not (equal? before after)))
    (test "one optimizer step per supervision step" 2 (trainer-step trainer))
    (test-assert "the loss of the same batch is lower after the step"
                 (< (field second 'loss) (field first 'loss)))))

(test-group "Supervision Records"
  (let* ((model (make-test-model n-sup: 3))
         (trainer (make-trm-trainer model learning-rate: 1e-3 ema-decay: #f))
         (records (trm-train-batch! trainer batch)))
    (test "N_sup records while no problem halts" 3 (length records))
    (test "supervision steps are numbered from 1" '(1 2 3)
          (map (lambda (r) (field r 'supervision-step)) records))
    (test "every problem takes part" '(2 2 2)
          (map (lambda (r) (field r 'active)) records))
    (test "no problem halts (halting bias -5)" '(0 0 0)
          (map (lambda (r) (field r 'halted)) records))
    (test "three optimizer steps" 3 (trainer-step trainer))
    (test-assert "the loss is the sum of its parts without z terms"
                 (every (lambda (r)
                          (close? (field r 'loss)
                                  (+ (field r 'ce) (field r 'halt-loss))
                                  1e-12))
                        records))
    (test-assert "accuracies are fractions"
                 (every (lambda (r)
                          (and (<= 0.0 (field r 'cell-accuracy) 1.0)
                               (<= 0.0 (field r 'exact-accuracy) 1.0)))
                        records))
    (test-assert "gradient norms are positive"
                 (every (lambda (r) (> (field r 'grad-norm) 0.0)) records))
    (test-assert "halted and solved: at most the halted problems"
                 (every (lambda (r) (<= 0 (field r 'halted-solved) (field r 'halted))) records))
    (test-assert "states are normalized: root mean square near 1"
                 (every (lambda (r) (and (close? (field r 'y-rms) 1.0 0.05)
                                         (close? (field r 'z-rms) 1.0 0.05)))
                        records))
    (test-assert "different problems give different states"
                 (every (lambda (r) (and (> (field r 'y-spread) 0.0)
                                         (> (field r 'z-spread) 0.0)))
                        records))
    (test-assert "the states change in every step"
                 (every (lambda (r) (and (> (field r 'y-change) 0.0)
                                         (> (field r 'z-change) 0.0)))
                        records)))
  (let* ((model (make-test-model n-sup: 2))
         (trainer (make-trm-trainer model learning-rate: 1e-3 ema-decay: #f))
         (same (list (car batch) (car batch)))
         (records (trm-train-batch! trainer same)))
    (test-assert "the same problem twice: no spread between the states"
                 (every (lambda (r) (and (< (field r 'y-spread) 1e-12)
                                         (< (field r 'z-spread) 1e-12)))
                        records))))

(test-group "Gradient Monitor"
  (let* ((model (make-test-model n-sup: 3))
         (monitor (make-gradient-monitor))
         (trainer (make-trm-trainer model learning-rate: 1e-3 ema-decay: #f
                                    gradient-monitor: monitor))
         (records (trm-train-batch! trainer batch))
         (health (lambda (r) (field r 'gradient-health))))
    (test "one monitor entry per supervision step" 3 (length (get-gradient-history monitor)))
    (test "entries carry the optimizer step before the update" '(0 1 2)
          (map (lambda (h) (alist-ref 'step h)) (get-gradient-history monitor)))
    (test-assert "every record carries its health check" (every health records))
    (test-assert "global norm as before clipping"
                 (every (lambda (r)
                          (close? (field r 'grad-norm)
                                  (alist-ref 'global-l2-norm (alist-ref 'stats (health r)))
                                  1e-9))
                        records))
    (test "one entry per parameter" (length (parameters model))
          (length (alist-ref 'layer-stats (alist-ref 'stats (health (car records))))))
    (test "no monitor, no health check" #f
          (alist-ref 'gradient-health
                     (car (trm-train-batch! (make-trm-trainer (make-test-model) ema-decay: #f)
                                            batch))))
    (test "the monitor is not a setting" #f
          (assq 'gradient-monitor (trainer-settings trainer)))))

(test-group "Learning Rate Schedule"
  (let* ((model (make-test-model n-sup: 3))
         (trainer (make-trm-trainer model learning-rate: 0.01 warmup-steps: 2
                                    ema-decay: #f))
         (records (trm-train-batch! trainer batch)))
    (test "linear warmup from 0, then constant" '(0.0 0.005 0.01)
          (map (lambda (r) (field r 'learning-rate)) records))
    (test "the optimizer holds the last rate" 0.01
          (get-learning-rate (trainer-optimizer trainer))))
  (let* ((model (make-test-model n-sup: 2))
         (trainer (make-trm-trainer model schedule: (lambda (k) (* 0.001 (+ k 1)))
                                    ema-decay: #f))
         (records (trm-train-batch! trainer batch)))
    (test "a given schedule is used" '(0.001 0.002)
          (map (lambda (r) (field r 'learning-rate)) records))))

(test-group "Attention Network"
  (let* ((model (make-test-model n-sup: 1 network: 'attention))
         (trainer (make-trm-trainer model learning-rate: 1e-2 weight-decay: 0.0
                                    ema-decay: #f))
         (first (car (trm-train-batch! trainer batch)))
         (second (car (trm-train-batch! trainer batch))))
    (test-assert "one step lowers the loss of the same batch"
                 (< (field second 'loss) (field first 'loss)))))

;;; ==================================================================
;;; Halting
;;; ==================================================================

;; A halting head that is positive for the first problem only.  The
;; head does not affect y, so the first step's y can be computed
;; beforehand; with w = yA - yB on position 0 and b = -w.(yA + yB)/2,
;; the halting logits are +|yA - yB|^2 / 2 and -|yA - yB|^2 / 2.
(define (halt-first-only! model)
  (let ((x (trm-embed model (map trm-example-tokens batch))))
    (let*-values (((y0 z0) (trm-initial-state model batch-size: 2))
                  ((y z logits q) (trm-deep-recursion model x y0 z0)))
      (let* ((ys (data->list y))
             (ya (take ys 8))
             (yb (take (drop ys (* L 8)) 8))
             (w (map - ya yb))
             (b (- (* 0.5 (apply + (map * w (map + ya yb)))))))
        (let ((wt (q-head-tensor model 'weight)))
          (for-each (lambda (i v) (f64vector-set! (tensor-data wt) i v)) (iota 8) w))
        (set-halt-bias! model b)))))

(test-group "Halting"
  (let* ((model (make-test-model n-sup: 3))
         (trainer (make-trm-trainer model ema-decay: #f)))
    (set-halt-bias! model 5.0)
    (let ((records (trm-train-batch! trainer batch)))
      (test "problems with a positive halting logit stop after the step" 1
            (length records))
      (test "both problems halted" 2 (field (car records) 'halted))
      (test "one optimizer step" 1 (trainer-step trainer))))

  (let* ((model (make-test-model n-sup: 2))
         (trainer (make-trm-trainer model learning-rate: 1e-3 ema-decay: #f)))
    (halt-first-only! model)
    (let ((records (trm-train-batch! trainer batch)))
      (test "first step: one of two problems halts" '(2 1)
            (list (field (car records) 'active) (field (car records) 'halted)))
      (test "second step: only the other problem is active" 1
            (field (cadr records) 'active))

      ;; The second step must be the second problem alone, continuing
      ;; from its own states.  Rebuild it by hand on an identical model
      ;; that takes the same first update.
      (let* ((reference (make-test-model n-sup: 1))
             (reference-trainer (make-trm-trainer reference learning-rate: 1e-3
                                                  ema-decay: #f))
             (second (cadr batch))
             (x (trm-embed reference (list (trm-example-tokens second)))))
        (halt-first-only! reference)
        (let*-values (((y0 z0) (trm-initial-state reference batch-size: 1))
                      ((y z logits q) (trm-deep-recursion reference x y0 z0)))
          (trm-train-batch! reference-trainer batch)
          (let*-values (((x) (trm-embed reference (list (trm-example-tokens second))))
                        ((y2 z2 logits2 q2) (trm-deep-recursion reference x y z))
                        ((ce) (cross-entropy-loss
                               (reshape logits2 (list L V))
                               (make-base-tensor (list->f64vector
                                                  (map exact->inexact
                                                       (trm-example-targets second)))
                                                 (list L) 'f64 #f)
                               from-logits: #t
                               mask: (list->f64vector
                                      (map exact->inexact (trm-example-mask second))))))
            (test-assert "the second step's loss is that of the remaining problem"
                         (close? (field (cadr records) 'ce)
                                 (car (data->list ce))
                                 1e-9))))))))

;;; ==================================================================
;;; Self-supervised terms
;;; ==================================================================

(test-group "Halting Exploration"
  ;; With a halting bias of +5 every problem would halt at step 1; with
  ;; exploration probability 1 each problem first runs to a minimum step
  ;; drawn from 2 .. N_sup.
  (let* ((model (make-test-model n-sup: 4))
         (trainer (make-trm-trainer model ema-decay: #f halt-exploration: 1.0
                                    rng: (make-rng 21))))
    (set-halt-bias! model 5.0)
    (let ((records (trm-train-batch! trainer batch)))
      (test "nobody halts at step 1" 0 (field (car records) 'halted))
      (test-assert "at least two steps" (>= (length records) 2))
      (test "every problem halts by N_sup" 2
            (apply + (map (lambda (r) (field r 'halted)) records)))
      (test "the setting is kept" 1.0
            (alist-ref 'halt-exploration (trainer-settings trainer)))))
  (let ((steps (lambda (seed)
                 (let* ((model (make-test-model n-sup: 4))
                        (trainer (make-trm-trainer model ema-decay: #f halt-exploration: 1.0
                                                   rng: (make-rng seed))))
                   (set-halt-bias! model 5.0)
                   (map (lambda (r) (field r 'halted)) (trm-train-batch! trainer batch))))))
    (test "the same generator seed draws the same minimum steps" (steps 5) (steps 5)))
  (let* ((model (make-test-model n-sup: 4))
         (trainer (make-trm-trainer model ema-decay: #f halt-exploration: 0.0
                                    rng: (make-rng 21))))
    (set-halt-bias! model 5.0)
    (test "probability 0: halting at step 1 as before" 1
          (length (trm-train-batch! trainer batch))))
  (test "the rule is per-step by default" 'per-step
        (alist-ref 'halt-exploration-rule (trainer-settings (make-trm-trainer (make-test-model)))))
  (test-assert "an unknown rule"
    (raises? (lambda () (make-trm-trainer (make-test-model) halt-exploration-rule: 'per-batch)))))

;; The halting counts per step of PROBLEMS problems that would all halt
;; at once, under full exploration with RULE, drawn as the trainer draws:
;; at the start of the batch one minimum per problem, and with the
;; per-step rule a new one for every remaining problem at every later
;; step, each from two uniform numbers of a generator made with SEED.
(define (simulated-halts rule seed problems n-sup)
  (let* ((rng (make-rng seed))
         (draw (lambda ()
                 (rng-uniform rng)    ; the exploration coin, always below 1
                 (+ 2 (min (- n-sup 2) (inexact->exact (floor (* (- n-sup 1) (rng-uniform rng)))))))))
    (let loop ((s 1) (mins (list-tabulate problems (lambda (i) (draw)))) (counts '()))
      (if (or (> s n-sup) (null? mins))
          (reverse counts)
          (let* ((mins (if (and (eq? rule 'per-step) (> s 1)) (map (lambda (m) (draw)) mins) mins))
                 (halts (map (lambda (m) (>= s m)) mins)))
            (loop (+ s 1)
                  (filter-map (lambda (h m) (and (not h) m)) halts mins)
                  (cons (count identity halts) counts)))))))

(test-group "Halting Exploration Rules"
  (let* ((n-sup 6)
         (problems (concatenate (make-list 6 batch)))
         (halts (lambda (rule seed)
                  (let* ((model (make-test-model n-sup: n-sup))
                         (trainer (make-trm-trainer model ema-decay: #f halt-exploration: 1.0
                                                    halt-exploration-rule: rule
                                                    rng: (make-rng seed))))
                    (set-halt-bias! model 5.0)
                    (map (lambda (r) (field r 'halted)) (trm-train-batch! trainer problems))))))
    (for-each
     (lambda (rule)
       (test (sprintf "~a: halting steps as the rule draws them" rule)
             (simulated-halts rule 31 (length problems) n-sup)
             (halts rule 31)))
     '(per-step per-problem))
    (test-assert "the two rules hold problems back differently"
      (not (equal? (halts 'per-step 31) (halts 'per-problem 31))))))

(test-group "Stablemax Cross-Entropy"
  (let* ((model (make-test-model n-sup: 1))
         (copy (make-trm (make-test-config n-sup: 1)
                         vars: (vars-map (lambda (t) (make-base-tensor (list->f64vector (data->list t))
                                                                        (tensor-shape t) 'f64 #f))
                                         (trm-vars model))))
         (trainer (make-trm-trainer model ema-decay: #f cross-entropy: 'stablemax))
         (r (car (trm-train-batch! trainer batch))))
    (let-values (((y0 z0) (trm-initial-state copy batch-size: 2)))
      (let-values (((y z logits q) (trm-deep-recursion copy (trm-embed copy (map trm-example-tokens batch))
                                                       y0 z0)))
        ;; The trainer's row weights: w / (sum of the problem's weights * B)
        (let ((ce (stablemax-cross-entropy-loss
                   (reshape logits (list (* 2 L) V))
                   (make-base-tensor (list->f64vector (map exact->inexact
                                                           (append-map trm-example-targets batch)))
                                     (list (* 2 L)) 'f64 #f)
                   reduction: 'sum
                   mask: (f64vector 0.125 0.125 0.125 0.125
                                    (/ 1.0 6) (/ 1.0 6) 0.0 (/ 1.0 6)))))
          (test-assert "the record is the stablemax cross-entropy of the logits"
            (close? (field r 'ce) (car (data->list ce)) 1e-12)))))
    (test "the setting is kept" 'stablemax (alist-ref 'cross-entropy (trainer-settings trainer)))
    (test "softmax by default" 'softmax
          (alist-ref 'cross-entropy (trainer-settings (make-trm-trainer (make-test-model)))))
    (test-assert "an unknown cross-entropy"
      (raises? (lambda () (make-trm-trainer (make-test-model) cross-entropy: 'sparsemax)))))
  (let* ((model (make-test-model n-sup: 2 seed: 3))
         (trainer (make-trm-trainer model learning-rate: 1e-2 ema-decay: #f cross-entropy: 'stablemax))
         (first (field (car (trm-train-batch! trainer batch)) 'ce)))
    (do ((k 0 (+ k 1))) ((= k 15)) (trm-train-batch! trainer batch))
    (test-assert "training lowers it" (< (field (car (trm-train-batch! trainer batch)) 'ce) first))))

;; Rewrites the checkpoint FILE as if saved before the trainer settings
;; KEYS existed.
(define (drop-saved-settings! file keys)
  (let* ((data (read-cbor-file file))
         (trainer (alist-ref 'trainer data))
         (settings (remove (lambda (p) (memq (car p) keys)) (alist-ref 'settings trainer))))
    (write-cbor-file file (alist-update 'trainer (alist-update 'settings settings trainer) data))))

(test-group "Checkpoints Saved Before the Exploration Rule"
  (let* ((file "test-trm-train-rule.cbor")
         (trainer (make-trm-trainer (make-test-model n-sup: 3) halt-exploration: 0.5
                                    rng: (make-rng 8))))
    (trm-train-batch! trainer batch)
    (save-trm-checkpoint file trainer)
    (drop-saved-settings! file '(halt-exploration-rule cross-entropy))
    (let-values (((old extra) (load-trm-checkpoint file))
                 ((given extra2) (load-trm-checkpoint file overrides: '((halt-exploration-rule . per-step)
                                                                        (cross-entropy . stablemax)))))
      (test "they load with the per-problem rule they used" 'per-problem
            (alist-ref 'halt-exploration-rule (trainer-settings old)))
      (test "and softmax" 'softmax (alist-ref 'cross-entropy (trainer-settings old)))
      (test "the settings may be given for them" '(per-step stablemax)
            (map (lambda (k) (alist-ref k (trainer-settings given)))
                 '(halt-exploration-rule cross-entropy))))
    (delete-file* file)))

(test-group "Self-Supervised Terms"
  (let* ((model (make-test-model n-sup: 1))
         (trainer (make-trm-trainer model lambda-consistency: 0.5 lambda-smoothness: 0.25
                                    ema-decay: #f))
         (r (car (trm-train-batch! trainer batch))))
    (test-assert "consistency is computed" (> (field r 'consistency) 0.0))
    (test "smoothness needs three states (n = 2 gives two)" 0.0 (field r 'smoothness))
    (test-assert "the loss includes the weighted terms"
                 (close? (field r 'loss)
                         (+ (field r 'ce) (field r 'halt-loss)
                            (* 0.5 (field r 'consistency))
                            (* 0.25 (field r 'smoothness)))
                         1e-12))))

;;; ==================================================================
;;; Evaluation
;;; ==================================================================

(test-group "Evaluation"
  (let* ((model (make-test-model n-sup: 3))
         (before (params->lists model))
         (result (trm-evaluate model batch)))
    (test "halting steps, one per problem (bias -5: never)" '(#f #f)
          (field result 'halt-steps))
    (test "exact accuracy after each step" 3 (length (field result 'step-exact-accuracy)))
    (test "no trace unless asked" #f (field result 'trace))
    (test-assert "accuracies are fractions"
                 (and (<= 0.0 (field result 'cell-accuracy) 1.0)
                      (<= 0.0 (field result 'exact-accuracy) 1.0)
                      (<= 0.0 (field result 'halted-exact-accuracy) 1.0)))
    (test-assert "evaluation leaves the parameters unchanged"
                 (equal? before (params->lists model)))
    (test "evaluation is deterministic" result (trm-evaluate model batch))
    (let ((trace (field (trm-evaluate model batch trace?: #t) 'trace)))
      (test "trace: one entry per step" 3 (length trace))
      (test-assert "trace: L token ids per problem"
                   (every (lambda (step)
                            (and (= (length step) 2)
                                 (every (lambda (p) (= (length p) L)) step)))
                          trace)))
    (test "no confidence unless asked" #f (field result 'confidence))
    (let* ((asked (trm-evaluate model batch trace?: #t confidence?: #t))
           (confidence (field asked 'confidence)))
      (test "confidence: one entry per step" 3 (length confidence))
      (test-assert "confidence: L values per problem, between 1/V and 1"
                   (every (lambda (step)
                            (and (= (length step) 2)
                                 (every (lambda (p)
                                          (and (= (length p) L)
                                               (every (lambda (c)
                                                        (<= (- (/ 1.0 V) 1e-12) c (+ 1.0 1e-12)))
                                                      p)))
                                        step)))
                          confidence))
      (test "confidence: the other entries are unchanged"
            (remove (lambda (e) (memq (car e) '(trace confidence))) result)
            (remove (lambda (e) (memq (car e) '(trace confidence))) asked)))
    (test "n-sup: limits the steps" 1
          (length (field (trm-evaluate model batch n-sup: 1) 'step-exact-accuracy)))
    (let ((logits (field result 'halt-logits))
          (solved (field result 'step-solved)))
      (test "halting logits: one list per step" 3 (length logits))
      (test-assert "halting logits: one per problem" (every (lambda (qs) (= 2 (length qs))) logits))
      (test-assert "halting logits are negative while no problem halts"
                   (every (lambda (qs) (every negative? qs)) logits))
      (test "solved flags: one list per step" 3 (length solved))
      (test "solved flags agree with the exact accuracy per step"
            (field result 'step-exact-accuracy)
            (map (lambda (ys) (exact->inexact (/ (count identity ys) 2))) solved)))
    ;; The halting weight starts at 0, so q is the bias: 1.0 gives
    ;; p = sigmoid(1) = 0.731 at every step.
    (set-halt-bias! model 1.0)
    (test "threshold 0.5: halt at step 1" '(1 1)
          (field (trm-evaluate model batch) 'halt-steps))
    (test "threshold 0.7: halt at step 1" '(1 1)
          (field (trm-evaluate model batch halt-threshold: 0.7) 'halt-steps))
    (test "threshold 0.9: never halt" '(#f #f)
          (field (trm-evaluate model batch halt-threshold: 0.9) 'halt-steps))
    (test "the threshold leaves the halting logits unchanged"
          (field (trm-evaluate model batch) 'halt-logits)
          (field (trm-evaluate model batch halt-threshold: 0.9) 'halt-logits))
    (test-assert "a threshold of 1 is an error"
                 (raises? (lambda () (trm-evaluate model batch halt-threshold: 1))))
    (test "logit threshold of 0.5" 0.0 (halt-logit-threshold 0.5))
    (test-assert "logit threshold of 0.9"
                 (close? (halt-logit-threshold 0.9) (log 9.0) 1e-12))
    (set-halt-bias! model 5.0)
    (let ((halting (trm-evaluate model batch)))
      (test "a positive halting logit gives halting step 1" '(1 1) (field halting 'halt-steps))
      (test-assert "and positive logits at every step"
                   (every (lambda (qs) (every positive? qs)) (field halting 'halt-logits)))))

  (let* ((model (make-test-model n-sup: 2))
         (trainer (make-trm-trainer model learning-rate: 1e-2 ema-decay: 0.5)))
    (trm-train-batch! trainer (list (car batch)))
    (let ((ema-params (tree-leaves (vars-params (trainer-eval-vars trainer)))))
      (test-assert "the EMA parameters lag behind the live ones"
                   (not (equal? (map data->list ema-params) (params->lists model))))
      (test "the EMA advanced once per optimizer step" 2
            (ema-num-updates (trainer-ema trainer))))))

;;; ==================================================================
;;; Learning a small task
;;; ==================================================================

(test-group "Learning to Copy"
  (let* ((model (make-test-model n-sup: 2))
         (trainer (make-trm-trainer model learning-rate: 1e-2 weight-decay: 0.0
                                    ema-decay: #f)))
    (do ((i 0 (+ i 1))) ((= i 40))
      (trm-train-batch! trainer batch))
    (let ((result (trm-evaluate model batch)))
      (test "every counted position is right" 1.0 (field result 'cell-accuracy))
      (test "both problems are solved" 1.0 (field result 'exact-accuracy))
      (test "the halting head learned to stop at once" '(1 1)
            (field result 'halt-steps)))))

;;; ==================================================================
;;; Checkpoints
;;; ==================================================================

(test-group "Checkpoints with Halting Exploration"
  (let* ((file "test-trm-train-exploration.cbor")
         (model (make-test-model n-sup: 3 dtype: 'f32 seed: 12))
         (trainer (make-trm-trainer model learning-rate: 1e-2 ema-decay: 0.9
                                    halt-exploration: 0.5 rng: (make-rng 8))))
    (trm-train-batch! trainer batch)
    (save-trm-checkpoint file trainer)
    (let-values (((loaded extra) (load-trm-checkpoint file)))
      (let* ((monitor (make-gradient-monitor))
             (monitored (let-values (((t e) (load-trm-checkpoint file gradient-monitor: monitor)))
                          t)))
        (test-assert "a loaded trainer records into the monitor it is given"
                     (begin (trm-train-batch! monitored batch)
                            (pair? (get-gradient-history monitor)))))
      (test "exploration setting restored" 0.5
            (alist-ref 'halt-exploration (trainer-settings loaded)))
      (test-assert "generator restored" (trainer-rng loaded))
      (test "training continues exactly, exploration draws included"
            (map (lambda (k) (trm-train-batch! trainer batch)) (iota 3))
            (map (lambda (k) (trm-train-batch! loaded batch)) (iota 3))))
    (delete-file* file)))

(test-group "Checkpoints"
  (let* ((file "test-trm-train-checkpoint.cbor")
         (model (make-test-model n-sup: 2 dtype: 'f32 seed: 11))
         (trainer (make-trm-trainer model learning-rate: 1e-2 warmup-steps: 3
                                    total-steps: 50 ema-decay: 0.9)))
    (trm-train-batch! trainer batch)
    (trm-train-batch! trainer batch)
    (save-trm-checkpoint file trainer extra: '((seed . 11) (epoch . 1)))
    (let-values (((loaded extra) (load-trm-checkpoint file)))
      (let ((model2 (trainer-model loaded)))
        (test-assert "extra data restored" (equal? '((seed . 11) (epoch . 1)) extra))
        (test "step count restored" (trainer-step trainer) (trainer-step loaded))
        (test "settings restored" (trainer-settings trainer) (trainer-settings loaded))
        (test "configuration restored"
              (trm-config->alist (trm-config model)) (trm-config->alist (trm-config model2)))
        (test "parameters restored" (params->lists model) (params->lists model2))
        (test "EMA parameters restored"
              (map data->list (tree-leaves (vars-params (trainer-eval-vars trainer))))
              (map data->list (tree-leaves (vars-params (trainer-eval-vars loaded)))))
        (test "optimizer state restored"
              (optimizer-state (trainer-optimizer trainer))
              (optimizer-state (trainer-optimizer loaded)))
        (test "same evaluation with the live parameters"
              (trm-evaluate model batch trace?: #t) (trm-evaluate model2 batch trace?: #t))
        (test "same evaluation with the EMA parameters"
              (trm-evaluate model batch vars: (trainer-eval-vars trainer) trace?: #t)
              (trm-evaluate model2 batch vars: (trainer-eval-vars loaded) trace?: #t))
        (test "training continues exactly: same records"
              (trm-train-batch! trainer batch) (trm-train-batch! loaded batch))
        (test "training continues exactly: same parameters"
              (params->lists model) (params->lists model2))
        (test "training continues exactly: same EMA parameters"
              (map data->list (tree-leaves (vars-params (trainer-eval-vars trainer))))
              (map data->list (tree-leaves (vars-params (trainer-eval-vars loaded)))))))
    (delete-file* file))

  (let* ((file "test-trm-train-checkpoint.cbor")
         (schedule (lambda (k) 0.001))
         (trainer (make-trm-trainer (make-test-model n-sup: 1) schedule: schedule)))
    (trm-train-batch! trainer batch)
    (save-trm-checkpoint file trainer)
    (test-assert "a custom schedule must be given again"
                 (raises? (lambda () (load-trm-checkpoint file))))
    (let-values (((loaded extra) (load-trm-checkpoint file schedule: schedule)))
      (test "with the schedule it loads" (trainer-step trainer) (trainer-step loaded))
      (test-assert "no extra data" (null? extra)))
    (delete-file* file))

  (let* ((file "test-trm-train-overrides.cbor")
         (trainer (make-trm-trainer (make-test-model n-sup: 1) learning-rate: 1e-2
                                    total-steps: 2)))
    (trm-train-batch! trainer batch)
    (trm-train-batch! trainer batch)
    (save-trm-checkpoint file trainer)
    (let-values (((kept e1) (load-trm-checkpoint file))
                 ((extended e2) (load-trm-checkpoint file overrides: '((total-steps . 4)))))
      (test "the saved decay has ended" 0.0
            (field (last (trm-train-batch! kept batch)) 'learning-rate))
      (test "an extended decay continues at its midpoint" 5e-3
            (field (last (trm-train-batch! extended batch)) 'learning-rate))
      (test "the step count is kept" (trainer-step trainer) (- (trainer-step extended) 1)))
    (test-assert "an unknown setting is rejected"
                 (raises? (lambda () (load-trm-checkpoint file overrides: '((no-such . 1))))))
    (test-assert "custom-schedule cannot be overridden"
                 (raises? (lambda ()
                            (load-trm-checkpoint file overrides: '((custom-schedule . #t))))))
    (delete-file* file))

  (let ((file "test-trm-train-checkpoint.cbor"))
    (write-cbor-file file '((format . something-else)))
    (test-assert "another kind of file is rejected"
                 (raises? (lambda () (load-trm-checkpoint file))))
    (delete-file* file)))

;;; ==================================================================
;;; Scaled updates and the weight of the cross-entropy
;;; ==================================================================

(define (param-ref model path)
  (tree-ref (vars-params (trm-vars model)) path))

(define (difference a b) (map - a b))

(define (norm xs) (sqrt (apply + (map (lambda (x) (* x x)) xs))))

(define (one-step model . options)
  ;; The parameters of MODEL before and after one supervision step.
  (let ((before (params->lists model))
        (trainer (apply make-trm-trainer model learning-rate: 1e-2 options)))
    (trm-train-batch! trainer batch)
    (values before (params->lists model))))

(define (all-close? as bs tol)
  (every (lambda (a b) (close? a b tol)) as bs))

(test-group "Scaled Updates"
  (let*-values (((m0) (make-test-model n-sup: 1))
                ((m1) (make-test-model n-sup: 1))
                ((m2) (make-test-model n-sup: 1))
                ((b0 a0) (one-step m0))
                ((b1 a1) (one-step m1 learning-rate-scales: '(("q-head" 0.0))))
                ((b2 a2) (one-step m2 learning-rate-scales: '(("q-head/w" 0.5) ("q-head" 2.0)))))
    (let* ((paths (map car (tree-paths (vars-params (trm-vars m0)))))
           (index (lambda (path) (list-index (lambda (p) (equal? p path)) paths)))
           (qw (index '(q-head weight)))
           (qb (index '(q-head bias)))
           (others (remove (lambda (i) (memv i (list qw qb))) (iota (length paths)))))
      (test-assert "the unscaled run moves the halting head"
        (> (norm (difference (list-ref a0 qw) (list-ref b0 qw))) 0))
      (test "a factor 0 freezes the halting head's weight" (list-ref b1 qw) (list-ref a1 qw))
      (test "and its bias" (list-ref b1 qb) (list-ref a1 qb))
      (test "and leaves the other parameters as without scaling"
            (map (lambda (i) (list-ref a0 i)) others) (map (lambda (i) (list-ref a1 i)) others))
      (test-assert "a factor 0.5 halves the update of the weight"
        (all-close? (difference (list-ref a2 qw) (list-ref b2 qw))
                    (map (lambda (d) (* 0.5 d)) (difference (list-ref a0 qw) (list-ref b0 qw)))
                    1e-12))
      (test-assert "the first matching prefix wins: the bias takes factor 2"
        (all-close? (difference (list-ref a2 qb) (list-ref b2 qb))
                    (map (lambda (d) (* 2.0 d)) (difference (list-ref a0 qb) (list-ref b0 qb)))
                    1e-12))))

  (let*-values (((m) (make-test-model n-sup: 1))
                ((before after) (one-step m max-update-ratio: 1e-3)))
    (test-assert "each update is at most 1e-3 of its parameter's norm"
      (every (lambda (b a)
               (or (zero? (norm b))
                   (<= (norm (difference a b)) (* (+ 1e-3 1e-12) (norm b)))))
             before after))
    (test-assert "and a parameter that was 0 is updated as it is"
      (every (lambda (b a) (or (positive? (norm b)) (positive? (norm a)))) before after)))

  (let* ((m (make-test-model n-sup: 1))
         (trainer (make-trm-trainer m learning-rate: 1e-2
                                    max-update-ratio: 1e-3 max-update-ratio-steps: 1))
         (within? (lambda (before after)
                    (every (lambda (b a)
                             (or (zero? (norm b))
                                 (<= (norm (difference a b)) (* (+ 1e-3 1e-12) (norm b)))))
                           before after)))
         (w0 (params->lists m))
         (w1 (begin (trm-train-batch! trainer batch) (params->lists m)))
         (w2 (begin (trm-train-batch! trainer batch) (params->lists m))))
    (test-assert "with max-update-ratio-steps 1 the first update is bounded"
      (within? w0 w1))
    (test-assert "and the second is not" (not (within? w1 w2))))

  (let*-values (((m0) (make-test-model n-sup: 1))
                ((m1) (make-test-model n-sup: 1))
                ((b0 a0) (one-step m0))
                ((b1 a1) (one-step m1 max-update-ratio: 1e-3 max-update-ratio-steps: 0)))
    (test "max-update-ratio-steps 0 bounds no update" a0 a1))

  (test-assert "max-update-ratio-steps must be a count"
    (raises? (lambda () (make-trm-trainer (make-test-model) max-update-ratio: 1e-3
                                          max-update-ratio-steps: 1.5))))

  (let ((m (make-test-model n-sup: 1)))
    (test-assert "learning-rate-scales must be (prefix factor) lists"
      (raises? (lambda () (make-trm-trainer m learning-rate-scales: '(("q-head" . 0.0)))))))
  (test-assert "max-update-ratio must be positive"
    (raises? (lambda () (make-trm-trainer (make-test-model) max-update-ratio: 0)))))

(test-group "Weight of the Cross-Entropy"
  (let*-values (((m0) (make-test-model n-sup: 1))
                ((m1) (make-test-model n-sup: 1))
                ((m2) (make-test-model n-sup: 1)))
    (let* ((r0 (trm-train-batch! (make-trm-trainer m0 learning-rate: 1e-2) batch))
           (before (data->list (param-ref m1 '(lm-head weight))))
           (r1 (trm-train-batch! (make-trm-trainer m1 learning-rate: 1e-2 weight-decay: 0.0
                                                   ce-loss-weight: 0.0)
                                 batch))
           (r2 (trm-train-batch! (make-trm-trainer m2 learning-rate: 1e-2 ce-loss-weight: 2.0)
                                 batch)))
      (test "the records report the unweighted cross-entropy"
            (field (car r0) 'ce) (field (car r2) 'ce))
      (test-assert "the loss counts the weighted one"
        (close? (field (car r2) 'loss) (+ (field (car r0) 'loss) (field (car r0) 'ce)) 1e-12))
      (test "without the cross-entropy and weight decay the output head stays"
            before (data->list (param-ref m1 '(lm-head weight))))))
  (test-assert "the am backend refuses a weight other than 1"
    (raises? (lambda () (make-trm-trainer (make-test-model) backend: 'am ce-loss-weight: 0.0)))))

(test-group "Checkpoints with Scaled Updates"
  (let* ((file "test-trm-train-scaled.cbor")
         (model (make-test-model n-sup: 1))
         (trainer (make-trm-trainer model learning-rate: 1e-2
                                    learning-rate-scales: '(("q-head" 0.0))
                                    max-update-ratio: 0.5)))
    (trm-train-batch! trainer batch)
    (save-trm-checkpoint file trainer)
    (let-values (((loaded extra) (load-trm-checkpoint file)))
      (test "the settings are kept" (trainer-settings trainer) (trainer-settings loaded))
      (test "training continues exactly"
            (begin (trm-train-batch! trainer batch) (params->lists model))
            (begin (trm-train-batch! loaded batch) (params->lists (trainer-model loaded)))))
    (let-values (((changed extra)
                  (load-trm-checkpoint file overrides: '((learning-rate-scales . ())
                                                         (max-update-ratio . #f)
                                                         (halt-loss-weight . 0.0)))))
      (test "overrides replace them" '(() #f 0.0)
            (map (lambda (k) (field (trainer-settings changed) k))
                 '(learning-rate-scales max-update-ratio halt-loss-weight))))
    (delete-file* file)))

(test-exit)

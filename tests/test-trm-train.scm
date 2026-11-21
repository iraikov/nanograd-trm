;;;; test-trm-train.scm
;;;;
;;;; Tests for TRM training and evaluation (nanograd-trm-train):
;;;; examples, trainer settings, one training step lowering the loss,
;;;; supervision-step records, the learning-rate schedule, halting
;;;; (halted problems leave the batch), the self-supervised terms,
;;;; evaluation, learning a small task, and checkpoints that continue
;;;; training exactly.

(import scheme
        (chicken base)
        (chicken condition)
        (chicken file)
        (chicken format)
        (srfi 1)
        (srfi 4)
        test
        yasos
        (only cbor write-cbor-file)
        nanograd-autograd
        nanograd-spec
        nanograd-optimizer
        nanograd-ema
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
                 (every (lambda (r) (> (field r 'grad-norm) 0.0)) records))))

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
    (test "n-sup: limits the steps" 1
          (length (field (trm-evaluate model batch n-sup: 1) 'step-exact-accuracy)))
    (set-halt-bias! model 5.0)
    (test "a positive halting logit gives halting step 1" '(1 1)
          (field (trm-evaluate model batch) 'halt-steps)))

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
    (write-cbor-file file '((format . something-else)))
    (test-assert "another kind of file is rejected"
                 (raises? (lambda () (load-trm-checkpoint file))))
    (delete-file* file)))

(test-exit)

;;;; test-health.scm
;;;;
;;;; Tests for nanograd-trm-health: the eigenvalues and effective ranks,
;;;; the relative spread, the update tracker and the trainer's update
;;;; monitor, the probe (trajectory, gain, cycle sensitivities and
;;;; sublayer spreads, strict against compiled and against
;;;; trm-recursion-gain), the status of synthetic records, and the
;;;; monitor on a short training run.

(import scheme
        (chicken base)
        (chicken condition)
        (chicken format)
        (srfi 1)
        (srfi 4)
        test
        yasos
        nanograd-autograd
        nanograd-spec
        nanograd-trm
        nanograd-trm-train
        nanograd-trm-health)

;;; ==================================================================
;;; Helpers
;;; ==================================================================

(define V 5)
(define L 4)

(define (make-config #!key (network 'mixer) (n-sup 3))
  (make-trm-config V L hidden-dim: 8 n-layers: 2 n: 2 T: 2 n-sup: n-sup
                   network: network dtype: 'f64 n-heads: 2 expansion: 2 multiple-of: 4))

(define (make-model seed #!key (network 'mixer) (n-sup 3))
  (make-trm (make-config network: network n-sup: n-sup) rng: (make-rng seed)))

(define (close? a b #!optional (tol 1e-10))
  (<= (abs (- a b)) (* tol (max 1.0 (abs a) (abs b)))))

(define (all-close? as bs #!optional (tol 1e-10))
  (and (= (length as) (length bs)) (every (lambda (a b) (close? a b tol)) as bs)))

(define (field alist key) (cdr (assq key alist)))

(define (tensor xs shape)
  (make-base-tensor (list->f64vector (map exact->inexact xs)) shape 'f64 #f))

(define (values-of t) (f64vector->list (tensor-data t)))

(define tokens '((1 2 0 4) (0 3 2 1) (2 0 4 3) (4 1 3 2) (3 4 1 0)))

(define examples
  (map (lambda (ts) (make-trm-example ts (map (lambda (t) (if (zero? t) 1 t)) ts)))
       tokens))

;;; ==================================================================
;;; Linear algebra
;;; ==================================================================

(test-group "symmetric eigenvalues"
  (test-assert "a diagonal matrix gives its diagonal, in decreasing order"
    (all-close? (symmetric-eigenvalues (f64vector 1.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 2.0) 3)
                '(3.0 2.0 1.0)))
  (test-assert "[[2 1] [1 2]] has eigenvalues 3 and 1"
    (all-close? (symmetric-eigenvalues (f64vector 2.0 1.0 1.0 2.0) 2) '(3.0 1.0)))
  (let* ((a (f64vector 4.0 1.0 0.5 -1.0
                       1.0 3.0 0.2 0.0
                       0.5 0.2 2.0 0.7
                       -1.0 0.0 0.7 1.0))
         (ls (symmetric-eigenvalues a 4)))
    (test-assert "the sum of the eigenvalues is the trace"
      (close? (apply + ls) 10.0))
    (test-assert "the sum of their squares is the squared Frobenius norm"
      (close? (apply + (map (lambda (l) (* l l)) ls))
              (apply + (map (lambda (x) (* x x)) (f64vector->list a)))))))

(test-group "effective rank"
  (test-assert "rows on one line through the mean have rank 1"
    (close? (effective-rank (f64vector 1.0 2.0 3.0  2.0 4.0 6.0  -1.0 -2.0 -3.0) 3 3) 1.0))
  (test-assert "equal orthogonal rows, uncentered, have full rank"
    (close? (effective-rank (f64vector 2.0 0.0 0.0  0.0 2.0 0.0  0.0 0.0 2.0) 3 3 center?: #f)
            3.0))
  (test-assert "two directions of equal size have rank 2"
    (close? (effective-rank (f64vector 1.0 0.0  -1.0 0.0  0.0 1.0  0.0 -1.0) 4 2) 2.0))
  (test "identical rows have rank 0 after centering" 0.0
        (effective-rank (f64vector 1.0 2.0 1.0 2.0) 2 2))
  (test-assert "state-rank reads a batch tensor's rows"
    (close? (state-rank (tensor '(1 0 -1 0 0 1 0 -1) '(4 1 2))) 2.0)))

(test-group "relative spread"
  (test "identical rows have spread 0" 0.0 (relative-spread (tensor '(1 2 1 2) '(2 2))))
  (test-assert "opposite rows have spread 1"
    (close? (relative-spread (tensor '(1 2 -1 -2) '(2 2))) 1.0)))

;;; ==================================================================
;;; Update ratios
;;; ==================================================================

(test-group "update tracker"
  (let* ((p (make-base-tensor (f64vector 3.0 4.0) '(2) 'f64 #t))
         (q (make-base-tensor (f64vector 0.0 0.0) '(2) 'f64 #t))
         (tracker (make-update-tracker (list p q) '("p" "q"))))
    (test "no update, no ratios" '() (update-tracker-take! tracker))
    (f64vector-set! (tensor-data p) 1 0.0)       ; |dW| 4, |W_before| 5, |W| 3
    (record-update! tracker 1 (list p q))
    (f64vector-set! (tensor-data p) 0 6.0)       ; |dW| 3, |W_before| 3, |W| 6
    (record-update! tracker 2 (list p q))
    (let ((taken (update-tracker-take! tracker)))
      (test "one entry per parameter" '("p" "q") (map car taken))
      (test-assert "the mean of 4/5 and 3/6" (close? (cadr (first taken)) (/ (+ 0.8 0.5) 2)))
      (test-assert "the largest ratio" (close? (caddr (first taken)) 0.8))
      (test "a parameter that stays 0 has ratio 0" '(0.0 0.0) (cdr (second taken))))
    (test "a take resets the ratios" '() (update-tracker-take! tracker))))

(test-group "the trainer calls its update monitor after every optimizer step"
  (let* ((model (make-model 3))
         (calls '())
         (monitor (object ((record-update! self step params)
                           (set! calls (cons (list step (length params)) calls)))))
         (trainer (make-trm-trainer model learning-rate: 1e-3 update-monitor: monitor))
         (records (trm-train-batch! trainer examples)))
    (test "one call per supervision step" (length records) (length calls))
    (test "with the step count after the step and every parameter"
          (map (lambda (s) (list s (length (parameters model)))) (iota (length records) 1))
          (reverse calls))))

;;; ==================================================================
;;; Probe
;;; ==================================================================

(test-group "probe on strict tensors"
  (let* ((model (make-model 5))
         (states (probe-trajectory model tokens)))
    (test "the initial states and one pair per supervision step" 4 (length states))
    (test "states of the probe's shape" (list (length tokens) L 8)
          (tensor-shape (car (last states))))
    (test-assert "the probe gain equals trm-recursion-gain"
      (all-close? (probe-gain model tokens) (trm-recursion-gain model tokens) 1e-9))
    (test-assert "given states change nothing"
      (all-close? (probe-gain model tokens states: states) (probe-gain model tokens)))
    (let-values (((sz sx ratio) (cycle-sensitivities model tokens (car (second states))
                                                     (cdr (second states)))))
      (test-assert "positive sensitivities" (and (> sz 0) (> sx 0)))
      (test-assert "the ratio is x over z" (close? ratio (/ sx sz))))))

(test-group "probe on compiled functions agrees with the strict probe"
  (let* ((model (make-model 6))
         (strict (probe-trajectory model tokens))
         (am (probe-trajectory model tokens backend: 'am)))
    (test-assert "the same states at every step"
      (every (lambda (a b) (and (all-close? (values-of (car a)) (values-of (car b)))
                                (all-close? (values-of (cdr a)) (values-of (cdr b)))))
             strict am))
    (test-assert "the same gain"
      (all-close? (probe-gain model tokens) (probe-gain model tokens backend: 'am) 1e-6))
    (let-values (((sz1 sx1 r1) (cycle-sensitivities model tokens (car (third strict))
                                                     (cdr (third strict))))
                 ((sz2 sx2 r2) (cycle-sensitivities model tokens (car (third strict))
                                                     (cdr (third strict)) backend: 'am)))
      (test-assert "the same cycle sensitivities"
        (all-close? (list sz1 sx1 r1) (list sz2 sx2 r2) 1e-6)))))

(test-group "sublayer spreads"
  (let* ((model (make-model 7))
         (states (probe-trajectory model tokens))
         (spreads (sublayer-spreads model tokens (car (car states)) (cdr (car states)))))
    (test "the parts of both blocks"
          '(x input block0/token-mix block0/norm1 block0/channel-mix block0/out
              block1/token-mix block1/norm1 block1/channel-mix block1/out)
          (map car spreads))
    (test-assert "spreads between 0 and 1.5"
      (every (lambda (e) (<= 0.0 (cdr e) 1.5)) spreads))
    (test "none for an attention network" #f
          (let ((m (make-model 7 network: 'attention)))
            (let ((s (probe-trajectory m tokens)))
              (sublayer-spreads m tokens (car (car s)) (cdr (car s))))))
    (test-assert "the embedding rank lies between 1 and V"
      (<= 1.0 (embedding-rank model) V))))

;;; ==================================================================
;;; Status and monitor
;;; ==================================================================

(test-group "status"
  (let ((plateau (log 6.0)))
    (test "on the plateau without spread: collapsed" 'collapsed
          (car (health-status-of '((ce . 1.79) (y-spread . 0.001)) plateau '())))
    (test "learning, with spread: healthy" 'healthy
          (car (health-status-of '((ce . 1.2) (y-spread . 0.8) (y-rank 3.0 4.0) (gain 1.0 0.9))
                                 plateau '())))
    (test "low spread above the plateau: warning" 'warning
          (car (health-status-of '((ce . 1.5) (y-spread . 0.1)) plateau '())))
    (test "the thresholds can be changed" 'healthy
          (car (health-status-of '((ce . 1.5) (y-spread . 0.1)) plateau
                                 '((warning-spread . 0.05)))))
    (test "above the plateau is not on it" 'healthy
          (car (health-status-of '((ce . 2.2) (y-spread . 0.9)) plateau '())))
    (test "a record without numbers is healthy" '(healthy)
          (health-status-of '((ce . #f)) plateau '()))))

(test-group "plateau watch"
  (let* ((plateau (log 6.0))
         (watch (make-plateau-watch plateau patience: 4 warn-after: 2))
         (observe (lambda (ces start)
                    (map (lambda (ce b) (plateau-observe! watch b ce))
                         ces (iota (length ces) start)))))
    (test "above the plateau: healthy" '(healthy healthy) (observe '(2.3 1.9) 1))
    (test "the plateau warns, then calls the run collapsed"
          '(healthy warning warning collapsed collapsed)
          (observe (list 1.79 1.80 1.78 1.791 1.79) 3))
    (test "the stretch began at batch 3" 3 (plateau-since watch))
    (test "and has 5 batches" 5 (plateau-streak watch))
    (test "a batch below the plateau ends it" '(healthy healthy) (observe '(1.6 1.79) 8))
    (test "and the count starts again" '(1 9) (list (plateau-streak watch) (plateau-since watch)))
    (test-assert "the margin below the plateau counts as on it"
      (begin (observe (list (- plateau 0.019)) 10) (= 2 (plateau-streak watch)))))
  (let ((watch (make-plateau-watch (log 6.0) patience: #f warn-after: 1)))
    (test "without patience the run is never called collapsed" '(warning warning warning)
          (map (lambda (b) (plateau-observe! watch b 1.79)) '(1 2 3)))))

(test-group "monitor on a short run"
  (let* ((model (make-model 8))
         (monitor (make-trm-health-monitor model tokens until: 2 every: 5 sublayer-every: 2))
         (trainer (make-trm-trainer model learning-rate: 1e-3 update-monitor: monitor))
         (row0 (health-record! monitor 0 '()))
         (records (trm-train-batch! trainer examples))
         (row1 (health-record! monitor 1 records)))
    (test "batch 0 has no update ratios" '() (field row0 'updates))
    (test "batch 0 has no cross-entropy" #f (field row0 'ce))
    (test "batch 1 counts the updates of the batch" (length records) (field row1 'opt-step))
    (test "one update ratio per parameter" (length (parameters model))
          (length (field row1 'updates)))
    (test-assert "ratios ordered min <= median <= max"
      (<= (field row1 'ratio-min) (field row1 'ratio-median) (field row1 'ratio-max)))
    (test-assert "the mean cross-entropy of the records"
      (close? (field row1 'ce) (/ (apply + (map (lambda (r) (field r 'ce)) records))
                                  (length records))))
    (test "ranks and gains for each supervision step" '(3 3 3)
          (map (lambda (k) (length (field row1 k))) '(y-rank z-rank gain)))
    (test "sublayers at even batches only" '(#t #f)
          (list (pair? (field row0 'sublayers)) (pair? (field row1 'sublayers))))
    (test-assert "a status" (memq (field row1 'status) '(healthy warning collapsed)))
    (test "due batches" '(#t #t #t #f #f #t #f)
          (map (lambda (b) (health-due? monitor b)) '(0 1 2 3 4 5 6)))
    (test "not due: no record" #f (health-record! monitor 3 records))
    (test "the history holds the records" 2 (length (health-history monitor)))
    (test "the status of the last record" (field row1 'status) (car (health-status monitor)))))

(test-exit)

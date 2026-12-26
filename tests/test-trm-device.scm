;;;; test-trm-device.scm
;;;;
;;;; Tests for training a TRM on a device (make-trm-trainer with device:),
;;;; run on the host device: whole batches in which problems halt, so
;;;; that halted problems keep their rows and the active rows are later
;;;; gathered into a smaller batch, with the MLP-Mixer and attention
;;;; networks in f64, against the am backend on the host (records,
;;;; parameters, EMA parameters and AdamW moments); evaluation on the
;;;; device arrays; checkpoints moving between a device trainer and a
;;;; host trainer; the gradient monitor; the bindings of problems at
;;;; given rows; and the options refused on a device.

(import scheme
        (chicken base)
        (chicken condition)
        (chicken file)
        (chicken format)
        (chicken string)
        (srfi 1)
        (srfi 4)
        test
        yasos
        nanograd-autograd
        nanograd-spec
        nanograd-optimizer
        (only nanograd-diagnostics make-gradient-monitor get-gradient-history)
        nanograd-trm
        nanograd-trm-am
        nanograd-trm-train
        (chicken port)
        (only array-morphisms-device-array host-device device-array? device-get device?
              device-name device-memory-info device-out-of-memory? device-out-of-memory-requested))

;;; ==================================================================
;;; Helpers
;;; ==================================================================

(define V 5)
(define L 4)

(define (make-model seed #!key (network 'mixer) (n-sup 4))
  (make-trm (make-trm-config V L hidden-dim: 8 n-layers: 2 n: 3 T: 2 n-sup: n-sup
                             network: network dtype: 'f64 n-heads: 2 expansion: 2 multiple-of: 4)
            rng: (make-rng seed)))

(define (values-of t) (f64vector->list (tensor-data t)))

(define (close? a b #!optional (tol 1e-10))
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (field alist key) (cdr (assq key alist)))

(define (error-message thunk)
  (condition-case (begin (thunk) #f)
    (e (exn) (get-condition-property e 'exn 'message ""))))

(define (error-says? thunk text)
  (let ((m (error-message thunk)))
    (and (string? m) (substring-index text m) #t)))

(define problems
  (list (list '(1 2 0 4) '(1 2 3 4) '(1 1 1 1))
        (list '(0 3 2 1) '(4 3 2 1) '(1 1 0 1))
        (list '(2 0 4 3) '(2 1 4 3) '(1 1 1 1))
        (list '(3 3 0 1) '(3 4 2 1) '(1 0 1 1))))

(define examples (map (lambda (p) (make-trm-example (car p) (cadr p) mask: (caddr p))) problems))

;; Eight problems, and five.
(define eight (append examples examples))
(define five (append examples (take examples 1)))

;; A trainer of a fresh copy of the same model.  A halting bias of +5
;; makes every problem halt as soon as it has had its minimum number of
;; steps, which full exploration draws from 2 .. N_sup, so problems leave
;; the batch at different steps.
(define (make-trainer device #!key (network 'mixer) (options '()))
  (let ((model (make-model 13 network: network)))
    (f64vector-set! (tensor-data (tree-ref (vars-params (trm-vars model)) '(q-head bias))) 0 5.0)
    (apply make-trm-trainer model learning-rate: 1e-2 halt-exploration: 1.0 rng: (make-rng 4)
           backend: 'am device: device learning-rate-scales: '(("q-head" 0.5)) options)))

(define (records-agree? rs rd)
  (every (lambda (bs bd)
           (and (= (length bs) (length bd))
                (every (lambda (s d)
                         (and (every (lambda (k) (equal? (field s k) (field d k)))
                                     '(supervision-step active halted halted-solved
                                       cell-accuracy exact-accuracy))
                              (every (lambda (k) (close? (list (field s k)) (list (field d k))))
                                     '(loss ce halt-loss consistency smoothness grad-norm
                                       learning-rate y-rms z-rms y-spread z-spread
                                       y-change z-change))))
                       bs bd)))
         rs rd))

(define (parameters-agree? a b)
  (every (lambda (x y) (close? (values-of x) (values-of y)))
         (parameters (trainer-model a)) (parameters (trainer-model b))))

(define (ema-agrees? a b)
  (every (lambda (x y) (close? (values-of x) (values-of y)))
         (tree-leaves (vars-params (trainer-eval-vars a)))
         (tree-leaves (vars-params (trainer-eval-vars b)))))

(define (moments-agree? a b)
  (every (lambda (x y)
           (every (lambda (k) (close? (f64vector->list (field x k)) (f64vector->list (field y k))))
                  '(m v)))
         (optimizer-buffers (trainer-optimizer a)) (optimizer-buffers (trainer-optimizer b))))

;;; ==================================================================
;;; Whole batches against the am backend on the host
;;; ==================================================================

(for-each
 (lambda (network)
   (test-group (sprintf "device trainer, ~a network, problems halting within batches" network)
     (let* ((host (make-trainer #f network: network))
            (dev (make-trainer (host-device) network: network))
            (rs (map (lambda (b) (trm-train-batch! host b)) (list eight five)))
            (rd (map (lambda (b) (trm-train-batch! dev b)) (list eight five))))
       (test "the trainer knows its device" #t (and (trainer-device dev) #t))
       (test "a host trainer has none" #f (trainer-device host))
       ;; In the batch of eight, a step runs with six problems, still in
       ;; eight rows (halted rows stay in place); in the batch of five,
       ;; later steps run on four and on two rows after gathers.
       (test "active problems per step, as on the host" (map (lambda (b) (map (lambda (r) (field r 'active)) b)) rs)
             (map (lambda (b) (map (lambda (r) (field r 'active)) b)) rd))
       (test-assert "some step runs with halted rows kept in place"
         (any (lambda (r) (< 4 (field r 'active) 8)) (car rd)))
       (test-assert "some steps run after a gather into fewer rows"
         (and (any (lambda (r) (= (field r 'active) 4)) (cadr rd))
              (any (lambda (r) (= (field r 'active) 2)) (cadr rd))))
       (test-assert "every supervision step record agrees within 1e-10" (records-agree? rs rd))
       (test "the same number of optimizer steps" (trainer-step host) (trainer-step dev))
       (test-assert "the parameters agree within 1e-10" (parameters-agree? host dev))
       (test-assert "the EMA parameters agree within 1e-10" (ema-agrees? host dev))
       (test-assert "the AdamW moments agree within 1e-10" (moments-agree? host dev))
       (test "the optimizer's step count is synced" (field (optimizer-state (trainer-optimizer host)) 'step)
             (field (optimizer-state (trainer-optimizer dev)) 'step))
       (let* ((arrays (trainer-eval-arrays dev))
              (eh (trm-evaluate (trainer-model host) eight vars: (trainer-eval-vars host) backend: 'am))
              (ed (trm-evaluate (trainer-model dev) eight backend: 'am arrays: arrays)))
         (test-assert "the evaluation arrays are device arrays" (every (lambda (a) (device-array? (cdr a))) arrays))
         (test "a host trainer has no evaluation arrays" #f (trainer-eval-arrays host))
         (test-assert "evaluation on the device arrays: halting logits agree within 1e-10"
           (every (lambda (a b) (close? a b)) (field eh 'halt-logits) (field ed 'halt-logits)))
         (for-each (lambda (k) (test (sprintf "evaluation on the device arrays: ~a" k) (field eh k) (field ed k)))
                   '(cell-accuracy exact-accuracy halt-steps step-exact-accuracy step-solved))))))
 '(mixer attention))

;;; ==================================================================
;;; Checkpoints
;;; ==================================================================

(test-group "checkpoints move between a device trainer and a host trainer"
  (let ((file "test-trm-device-checkpoint.cbor")
        (dev (make-trainer (host-device)))
        (reference (make-trainer #f)))
    (trm-train-batch! dev eight)
    (trm-train-batch! reference eight)
    (save-trm-checkpoint file dev)
    (let-values (((on-host extra) (load-trm-checkpoint file))
                 ((on-device extra2) (load-trm-checkpoint file device: (host-device))))
      (test "a checkpoint of a device trainer loads on the host" #f (trainer-device on-host))
      (test-assert "and on a device" (trainer-device on-device))
      (test "the step count is kept" (trainer-step dev) (trainer-step on-host))
      (let ((rr (trm-train-batch! reference five))
            (rh (trm-train-batch! on-host five))
            (rd (trm-train-batch! on-device five)))
        (test-assert "the host trainer continues the device run" (records-agree? (list rr) (list rh)))
        (test-assert "so does the device trainer" (records-agree? (list rr) (list rd)))
        (test-assert "parameters after the next batch agree" (parameters-agree? reference on-device))
        (test-assert "and the EMA parameters" (ema-agrees? reference on-device)))
      ;; Back the other way: the host trainer's checkpoint onto a device.
      (save-trm-checkpoint file on-host)
      (let-values (((again extra3) (load-trm-checkpoint file device: (host-device))))
        (let ((rr (trm-train-batch! reference eight))
              (ra (trm-train-batch! again eight)))
          (test-assert "a host trainer's checkpoint continues on a device" (records-agree? (list rr) (list ra)))
          (test-assert "with the same parameters" (parameters-agree? reference again)))))
    (when (file-exists? file) (delete-file file))))

;;; ==================================================================
;;; Gradient monitor
;;; ==================================================================

(test-group "the gradient monitor of a device trainer"
  (let* ((mh (make-gradient-monitor))
         (md (make-gradient-monitor))
         (host (make-trainer #f options: (list gradient-monitor: mh)))
         (dev (make-trainer (host-device) options: (list gradient-monitor: md)))
         (rh (trm-train-batch! host eight))
         (rd (trm-train-batch! dev eight))
         (norm (lambda (r) (alist-ref 'global-l2-norm (alist-ref 'stats (field r 'gradient-health))))))
    (test "one monitor entry per supervision step" (length rd) (length (get-gradient-history md)))
    (test-assert "every record carries its health check" (every (lambda (r) (assq 'gradient-health r)) rd))
    (test-assert "the monitor's norms agree with the host's within 1e-10"
      (close? (map norm rh) (map norm rd)))))

;;; ==================================================================
;;; Problems at given rows
;;; ==================================================================

(test-group "bindings of problems at given rows"
  (let* ((model (make-model 3))
         (tokens (map car problems))
         (targets (map cadr problems))
         (weights (map caddr problems)))
    (let-values (((y z) (trm-initial-state model batch-size: 4)))
      (let ((b (trm-am-train-bindings model (take tokens 2) y z (take targets 2) (take weights 2)
                                      rows: 4 positions: '(0 1))))
        (test-assert "rows without a problem have valid weight 0"
          (equal? '(1.0 1.0 0.0 0.0) (f64vector->list (tensor-data (field b 'valid)))))))
    (let-values (((y z) (trm-initial-state model batch-size: 2)))
      (test-assert "positions must increase"
        (error-says? (lambda () (trm-am-train-bindings model (take tokens 2) y z (take targets 2) (take weights 2)
                                                       rows: 4 positions: '(2 1)))
                     "increasing row numbers"))
      (test-assert "a strict state cannot take rows other than the first"
        (error-says? (lambda () (trm-am-train-bindings model (take tokens 2) y z (take targets 2) (take weights 2)
                                                       rows: 4 positions: '(1 3)))
                     "must be a device array")))))

;;; ==================================================================
;;; Options refused on a device
;;; ==================================================================

(test-group "options refused on a device"
  (test-assert "the strict backend"
    (error-says? (lambda () (make-trm-trainer (make-model 3) device: (host-device)))
                 "give backend: 'am"))
  (test-assert "max-update-ratio"
    (error-says? (lambda () (make-trm-trainer (make-model 3) backend: 'am device: (host-device)
                                              max-update-ratio: 0.1))
                 "max-update-ratio is not supported"))
  (test-assert "an update monitor"
    (error-says? (lambda () (make-trm-trainer (make-model 3) backend: 'am device: (host-device)
                                              update-monitor: (make-gradient-monitor)))
                 "update-monitor is not supported"))
  (test-assert "a device that is not one"
    (error-says? (lambda () (make-trm-trainer (make-model 3) backend: 'am device: 'cuda))
                 "not a device"))
  (test-assert "evaluation arrays without the am backend"
    (error-says? (lambda () (trm-evaluate (make-model 3) examples arrays: '((x . 1))))
                 "give backend: 'am")))

(test-group "the device memory check"
  ;; A device that reports the memory given, as a GPU device does.
  (define (device-with free #!optional (total (* 1024 1024 1024)))
    (object ((device? self) #t)
            ((device-name self) "test device")
            ((device-memory-info self)
             `((total . ,total) (free . ,free) (free-estimated? . #f) (held . 0)
               (held-by . ()) (max-allocation . ,total)))))
  (define margin (* 64 1024 1024))
  (let* ((model (make-model 1))
         (e (trm-device-memory-check model (host-device) 16)))
    (test-assert "the step has buffers" (> (field e 'step) 0))
    (test-assert "the largest buffer is among them" (<= (field e 'largest) (field e 'step)))
    (test-assert "the state holds the parameters and y and z" (> (field e 'state) 0))
    (test "needed is the step and the state" (+ (field e 'step) (field e 'state)) (field e 'needed))
    (test-assert "all batch sizes need more than the full batch" (> (field e 'all-sizes) (field e 'needed)))
    (test-assert "the host device reports no memory" (not (assq 'free e)))
    (let ((e2 (trm-device-memory-check model (device-with (* 1024 1024 1024)) 16)))
      (test "a device with room gives the same estimate" (field e 'needed) (field e2 'needed))
      (test "and reports its free memory" (* 1024 1024 1024) (field e2 'free)))
    (let ((exn (condition-case (begin (trm-device-memory-check model (device-with (+ margin (field e 'needed) -1)) 16) #f)
                 (x (device-out-of-memory) x))))
      (test-assert "a device without room refuses" (device-out-of-memory? exn))
      (test "the refusal asks for the step and the state" (field e 'needed) (device-out-of-memory-requested exn))
      (let ((m (get-condition-property exn 'exn 'message "")))
        (test-assert "it names the training and the batch"
          (substring-index "training the TRM model (hidden size 8) with batches of 16 problems" m))
        (test-assert "it names the step's buffers" (substring-index "The supervision step's" m))
        (test-assert "it suggests a smaller batch" (substring-index "a batch of at most about" m))))
    (let* ((free (+ margin (quotient (+ (field e 'needed) (field e 'all-sizes)) 2)))
           (text (call-with-output-string
                  (lambda (port)
                    (parameterize ((current-error-port port))
                      (trm-device-memory-check model (device-with free) 16))))))
      (test-assert "when only the full batch fits it warns about the smaller sizes"
        (substring-index "also runs at the smaller sizes 8, 4, 2, 1" text)))))

(test-exit)

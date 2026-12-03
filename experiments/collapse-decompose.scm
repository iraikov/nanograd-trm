;;;; collapse-decompose.scm - what each part of the loss does to the recursion
;;;
;;; Usage (from the project directory):
;;;
;;;   csi -s experiments/collapse-decompose.scm CHECKPOINT ... [out=FILE] [probe-size=32]
;;;       [variants=full,ce-only,halt-only,none]
;;;
;;; Each CHECKPOINT is a checkpoint written by sudoku-train.scm (for
;;; example runs/A/checkpoint-4.cbor), in a run directory that holds the
;;; run's settings.scm and train.cbor.  From each checkpoint the script
;;; trains the batch that the run would have trained next, once per
;;; variant, on strict tensors, each time from the checkpoint's state:
;;;
;;;   full        with the run's loss
;;;   ce-only     with the cross-entropy alone (halt-loss-weight 0)
;;;   halt-only   with the halting loss alone (ce-loss-weight 0)
;;;   none        with neither (both weights 0)
;;;
;;; The optimizer state comes from the checkpoint, so every variant
;;; still moves the weights by the optimizer's momentum and weight
;;; decay; the variant none measures that part alone.  The option
;;; variants selects some of the variants, by name, separated by commas.
;;;
;;; and probes the live model before and after each, on the first
;;; probe-size training puzzles (unaugmented), as health=#t does: the
;;; probe gain after the first and the last supervision step, the
;;; spread and effective rank of y after those steps, and the
;;; sensitivities of one latent recursion from the initial states to z
;;; and to x, with their ratio.  It also reports the batch's mean
;;; cross-entropy and halting loss and the size of the batch's update,
;;; ||W_after - W_before|| / ||W_before|| over all parameters, over the
;;; halting head (q-head) and over the output head (lm-head).
;;;
;;; Writes FILE (default runs/collapse/decompose.tsv), one row per
;;; checkpoint and variant (before, then the chosen variants), and prints
;;; the change of each probe value from before.

(import scheme
        (chicken base)
        (chicken format)
        (chicken pathname)
        (chicken process-context)
        (chicken string)
        (srfi 1)
        (srfi 4)
        (only (srfi 13) string-prefix? string-pad-right)
        (only tabular writer)
        (only nanograd-spec rng-uniform rng-from-state vars-params tree-paths path->string)
        nanograd-autograd
        nanograd-trm
        nanograd-trm-train
        nanograd-trm-sudoku
        nanograd-trm-health)

;;; ==================================================================
;;; Arguments
;;; ==================================================================

(define-values (options checkpoints)
  (partition (lambda (arg) (substring-index "=" arg)) (command-line-arguments)))

(define (option name default)
  (let ((hit (find (lambda (o) (string-prefix? (string-append name "=") o)) options)))
    (if hit (substring hit (+ (string-length name) 1)) default)))

(define out-path (option "out" "runs/collapse/decompose.tsv"))
(define probe-size (string->number (option "probe-size" "32")))

(when (null? checkpoints)
  (error "give one or more checkpoints"))

;;; ==================================================================
;;; The next batch of a run, as sudoku-train.scm draws it
;;; ==================================================================

(define (shuffled-indices n rng)
  (let ((v (list->vector (iota n))))
    (do ((i (- n 1) (- i 1))) ((< i 1) (vector->list v))
      (let* ((j (min i (inexact->exact (floor (* (+ i 1) (rng-uniform rng))))))
             (t (vector-ref v i)))
        (vector-set! v i (vector-ref v j))
        (vector-set! v j t)))))

(define (size->shape size)
  (case size
    ((4) shape-4x4)
    ((6) shape-6x6)
    ((9) shape-9x9)
    (else (error "size must be 4, 6 or 9" size))))

(define (next-batch-examples settings puzzles extra)
  ;; The examples of the batch after the checkpoint whose extra data is
  ;; EXTRA, drawn with the run's data generator.
  (let* ((rng (rng-from-state (alist-ref 'rng-state extra)))
         (order (alist-ref 'order extra))
         (order (if (null? order) (shuffled-indices (vector-length puzzles) rng) order))
         (indices (take order (min (alist-ref 'batch settings) (length order))))
         (shape (size->shape (alist-ref 'size settings))))
    (map (lambda (i)
           (let ((p (vector-ref puzzles i)))
             (sudoku-puzzle->trm-example
              (if (alist-ref 'augment settings)
                  (sudoku-transform-puzzle (random-sudoku-transform shape rng) p)
                  p))))
         indices)))

;;; ==================================================================
;;; Probe and update sizes
;;; ==================================================================

(define (number-list t)
  (let ((v (tensor-data t)))
    (if (f32vector? v) (f32vector->list v) (f64vector->list v))))

(define (named-parameters model)
  ;; (name . list of numbers) for every parameter.
  (map (lambda (e) (cons (path->string (car e)) (number-list (cdr e))))
       (tree-paths (vars-params (trm-vars model)))))

(define (update-ratio before after prefix)
  ;; ||after - before|| / ||before|| over the parameters whose name
  ;; starts with PREFIX ("" for all).
  (let loop ((bs before) (as after) (d 0.0) (n 0.0))
    (cond ((null? bs) (if (zero? n) 0.0 (sqrt (/ d n))))
          ((string-prefix? prefix (caar bs))
           (loop (cdr bs) (cdr as)
                 (+ d (fold (lambda (b a s) (+ s (* (- a b) (- a b)))) 0.0 (cdar bs) (cdar as)))
                 (+ n (fold (lambda (b s) (+ s (* b b))) 0.0 (cdar bs)))))
          (else (loop (cdr bs) (cdr as) d n)))))

(define (probe model tokens)
  ;; The probe values of MODEL's live parameters, as an association list.
  (let* ((states (probe-trajectory model tokens))
         (gain (probe-gain model tokens states: states))
         (first-y (car (second states)))
         (last-y (car (last states))))
    (let-values (((sz sx ratio) (cycle-sensitivities model tokens (car (first states))
                                                     (cdr (first states)))))
      `((gain-first . ,(first gain))
        (gain-last . ,(last gain))
        (y-spread-first . ,(relative-spread first-y))
        (y-spread-last . ,(relative-spread last-y))
        (y-rank-first . ,(state-rank first-y))
        (y-rank-last . ,(state-rank last-y))
        (cycle-z . ,sz)
        (cycle-x . ,sx)
        (cycle-ratio . ,ratio)))))

(define probe-keys
  '(gain-first gain-last y-spread-first y-spread-last y-rank-first y-rank-last
    cycle-z cycle-x cycle-ratio))

(define (mean xs) (if (null? xs) 0.0 (/ (apply + xs) (length xs))))

;;; ==================================================================
;;; Variants
;;; ==================================================================

(define all-variants
  '((full)
    (ce-only (halt-loss-weight . 0.0))
    (halt-only (ce-loss-weight . 0.0))
    (none (ce-loss-weight . 0.0) (halt-loss-weight . 0.0))))

(define variants
  (let ((names (map string->symbol
                    (string-split (option "variants" "full,ce-only,halt-only,none") ","))))
    (map (lambda (name)
           (or (assq name all-variants) (error "unknown variant" name)))
         names)))

(define (decompose checkpoint)
  ;; The rows of CHECKPOINT: before, then one per variant.
  (let* ((dir (pathname-directory checkpoint))
         (settings (with-input-from-file (make-pathname dir "settings.scm") read))
         (puzzles (list->vector
                   (sudoku-dataset-puzzles (read-sudoku-dataset (make-pathname dir "train.cbor")))))
         (tokens (map (lambda (p) (sudoku-grid->tokens (sudoku-puzzle-grid p)))
                      (take (vector->list puzzles) (min probe-size (vector-length puzzles)))))
         (load (lambda (overrides)
                 (load-trm-checkpoint checkpoint
                                      overrides: (cons '(backend . strict) overrides)))))
    (let-values (((trainer extra) (load '())))
      (let* ((batch (alist-ref 'batch extra))
             (examples (next-batch-examples settings puzzles extra))
             (before (probe (trainer-model trainer) tokens))
             (rows
              (cons
               (append `((checkpoint . ,checkpoint) (batch . ,batch) (variant . before)
                         (steps . 0) (ce . #f) (halt-loss . #f)
                         (update-all . 0.0) (update-q-head . 0.0) (update-lm-head . 0.0))
                       before)
               (map (lambda (variant)
                      (let-values (((trainer extra) (load (cdr variant))))
                        (let* ((model (trainer-model trainer))
                               (w0 (named-parameters model))
                               (records (trm-train-batch! trainer examples))
                               (w1 (named-parameters model)))
                          (append
                           `((checkpoint . ,checkpoint) (batch . ,batch) (variant . ,(car variant))
                             (steps . ,(length records))
                             (ce . ,(mean (map (lambda (r) (alist-ref 'ce r)) records)))
                             (halt-loss . ,(mean (map (lambda (r) (alist-ref 'halt-loss r))
                                                      records)))
                             (update-all . ,(update-ratio w0 w1 ""))
                             (update-q-head . ,(update-ratio w0 w1 "q-head"))
                             (update-lm-head . ,(update-ratio w0 w1 "lm-head")))
                           (probe model tokens)))))
                    variants))))
        (printf "~A (batch ~A):~%" checkpoint batch)
        (printf "  ~A~A~%" (string-pad-right "" 12)
                (apply string-append (map (lambda (k) (string-pad-right (symbol->string k) 15))
                                          probe-keys)))
        (for-each (lambda (row)
                    (printf "  ~A~A~%" (string-pad-right (symbol->string (alist-ref 'variant row)) 12)
                            (apply string-append
                                   (map (lambda (k)
                                          (let ((v (alist-ref k row)) (b (alist-ref k before)))
                                            (string-pad-right
                                             (if (eq? (alist-ref 'variant row) 'before)
                                                 (number->text v)
                                                 (string-append (if (>= v b) "+" "")
                                                                (number->text (- v b))))
                                             15)))
                                        probe-keys))))
                  rows)
        rows))))

(define (number->text x)
  (cond ((and (number? x) (exact? x)) (number->string x))
        ((number? x) (number->string (/ (round (* 10000 x)) 10000)))
        (else "-")))

(define columns
  (append '(checkpoint batch variant steps ce halt-loss update-all update-q-head update-lm-head)
          probe-keys))

(let ((rows (append-map decompose checkpoints)))
  (call-with-output-file out-path
    (lambda (port)
      (let ((w (writer port delimiter: #\tab)))
        (w (map symbol->string columns))
        (for-each (lambda (row)
                    (w (map (lambda (k)
                              (let ((v (alist-ref k row)))
                                (cond ((not v) "-")
                                      ((number? v) (number->text v))
                                      (else (->string v)))))
                            columns)))
                  rows))))
  (printf "Wrote ~A rows to ~A~%" (length rows) out-path))

;;;; sudoku-analyze.scm - analyse a trained TRM on Sudoku puzzles
;;;
;;; Usage (from the project directory):
;;;
;;;   OPENBLAS_NUM_THREADS=1 csi -s experiments/sudoku-analyze.scm runs/NAME [key=value ...]
;;;
;;; Reads checkpoint.cbor of a run made by sudoku-train.scm, evaluates the
;;; model on a set of puzzles over all N_sup steps, and writes into the run
;;; directory:
;;;
;;;   report.txt     accuracy, the adaptive-thinking report (Spearman
;;;                  correlation of the halting step with the solver's
;;;                  difficulty measures, mean halting step by number of
;;;                  blanks and by search nodes), the halting report (the
;;;                  halting head as a classifier of solved answers at each
;;;                  step, stricter thresholds, calibration, and the
;;;                  puzzles it halts while wrong), the symmetry classes
;;;                  (how many puzzles are variants of a training puzzle,
;;;                  and the accuracy on those and on the others) and the
;;;                  reasoning traces of a few puzzles
;;;   puzzles.tsv    one line per puzzle: halting step, solved, nodes,
;;;                  updates, guesses, blanks, first correct step, revised
;;;                  cells, and whether its symmetry class occurs in
;;;                  training
;;;   halting.tsv    one line per puzzle and step: halting logit q, its
;;;                  probability p = sigmoid(q), solved, and whether the
;;;                  model halts at that step
;;;   traces.tsv     one line per cell and step of the traced puzzles: the
;;;                  reason it was picked, the given digit (0 for a blank),
;;;                  the solution, the predicted digit and its probability
;;;                  (confidence), whether it is wrong and whether it
;;;                  changed since the previous step, and the halting
;;;                  probability of the step; experiments/sudoku-traces.scm
;;;                  draws them
;;;
;;; The .tsv files are tab-separated, for plotting; experiments/show-log.scm
;;; shows them aligned.
;;;
;;; Settings:
;;;   set=test|train|fresh|csv  the puzzles: the run's held-out puzzles (the
;;;                  default), its training puzzles, or COUNT new puzzles
;;;                  of the run's size and min-givens generated with SEED,
;;;                  none equal to a training puzzle
;;;   set=csv csv=PATH  the first COUNT puzzles of a CSV file in the
;;;                  Sudoku-Extreme layout (columns question and answer)
;;;   count=N, seed=S  for set=fresh (defaults 2000 and 101); count also
;;;                  for set=csv
;;;   node-bands=(B1 ...)  for set=fresh: equal shares from these bands of
;;;                  solver node counts, as the node-bands setting of
;;;                  sudoku-train.scm (default: the run's node-bands; #f
;;;                  for plain generation)
;;;   bands=(B1 ...)  lower bounds of the node bands in the report's table
;;;                  of halting steps by band (default: the node-bands of
;;;                  the puzzles, or (1 2 3 5))
;;;   vars=ema|live  the EMA parameters (the default) or the live ones;
;;;                  training takes the halting target from the live
;;;                  parameters
;;;   halt-threshold=T  a puzzle halts at the first step with halting
;;;                  probability above T (default 0.5, the rule of
;;;                  training)
;;;   traces=N       puzzles whose traces are drawn (default 5): those hard
;;;                  for the network, picked for the latest first correct
;;;                  step, the most revised cells, a wrong halt (halted
;;;                  before its first correct step), never correct, and,
;;;                  for contrast, the most solver nodes
;;;   rules=naked|hidden  solver rules for the difficulty measures
;;;
;;; With set=test, vars=ema and halt-threshold=0.5 the files are named as
;;; above; otherwise the set, vars and threshold are added to the names,
;;; as in report-fresh.txt, halting-live.tsv or report-fresh-h0.9.txt;
;;; a CSV set adds -csv and the file name, as in report-csv-test.txt.
;;; A fresh set with node-bands given on the command line adds -bands, as
;;; in report-fresh-bands.txt, or -plain when they are #f.

(import scheme
        (chicken base)
        (chicken format)
        (chicken io)
        (chicken pathname)
        (chicken port)
        (chicken process-context)
        (chicken sort)
        (chicken string)
        (srfi 1)
        (srfi 69)
        nanograd-trm
        nanograd-trm-train
        nanograd-trm-sudoku
        nanograd-trm-analysis
        (only tabular writer))

(define args (command-line-arguments))

(when (null? args)
  (error "give the run directory"))

(define run-dir (car args))

(define options
  (map (lambda (arg)
         (let ((i (or (substring-index "=" arg) (error "options are key=value" arg))))
           (let ((key (string->symbol (substring arg 0 i)))
                 (value (substring arg (+ i 1))))
             (cons key (if (eq? key 'csv) value (with-input-from-string value read))))))
       (cdr args)))

(define (option key default) (alist-ref key options eq? default))

(define (run-file name) (make-pathname run-dir name))

(define-values (trainer extra) (load-trm-checkpoint (run-file "checkpoint.cbor")))
(define model (trainer-model trainer))
(define n-sup (trm-config-n-sup (trm-config model)))
(define rules (option 'rules 'naked))
(define set-name (option 'set 'test))
(define live? (eq? (option 'vars 'ema) 'live))
(define halt-threshold (option 'halt-threshold 0.5))

(unless (memq set-name '(test train fresh csv))
  (error "set must be test, train, fresh or csv" set-name))

(define run-shape
  (case (alist-ref 'size (with-input-from-file (run-file "settings.scm") read))
    ((4) shape-4x4) ((6) shape-6x6) ((9) shape-9x9)))

(define run-settings (with-input-from-file (run-file "settings.scm") read))

(define bands-given? (and (assq 'node-bands options) #t))

(define node-bands
  ;; The node bands of the puzzles: for a fresh set those given on the
  ;; command line, otherwise the run's.
  (if (and bands-given? (eq? set-name 'fresh))
      (option 'node-bands #f)
      (alist-ref 'node-bands run-settings eq? #f)))

(define (fresh-puzzles)
  ;; COUNT new puzzles of the run's size and min-givens, none equal to a
  ;; training puzzle; in equal shares from NODE-BANDS when given.
  (let* ((shape (case (alist-ref 'size run-settings)
                  ((4) shape-4x4) ((6) shape-6x6) ((9) shape-9x9)))
         (key (lambda (p) (sudoku-grid->tokens (sudoku-puzzle-grid p))))
         (seen (make-hash-table equal?))
         (count (option 'count 2000))
         (seed (option 'seed 101))
         (min-givens (alist-ref 'min-givens run-settings)))
    (for-each (lambda (p) (hash-table-set! seen (key p) #t))
              (sudoku-dataset-puzzles (read-sudoku-dataset (run-file "train.cbor"))))
    (if node-bands
        (sudoku-dataset-puzzles
         (generate-stratified-sudoku-dataset shape count node-bands
                                             seed: seed min-givens: min-givens
                                             exclude: (lambda (p)
                                                        (hash-table-exists? seen (key p)))))
        (let ((fresh (remove (lambda (p) (hash-table-exists? seen (key p)))
                             (sudoku-dataset-puzzles
                              (generate-sudoku-dataset shape count
                                                       seed: seed min-givens: min-givens)))))
          (printf "~A of ~A generated puzzles differ from the training puzzles~%"
                  (length fresh) count)
          fresh))))

(define puzzles
  (case set-name
    ((test) (sudoku-dataset-puzzles (read-sudoku-dataset (run-file "test.cbor"))))
    ((train) (sudoku-dataset-puzzles (read-sudoku-dataset (run-file "train.cbor"))))
    ((fresh) (fresh-puzzles))
    ((csv) (sudoku-dataset-puzzles
            (read-sudoku-csv (or (option 'csv #f) (error "set=csv needs csv=PATH"))
                             run-shape limit: (option 'count 2000))))))

(define (output-file base extension)
  ;; BASE.EXTENSION in the run directory, with the set and vars added to
  ;; the name unless they are the defaults.
  (run-file (string-append base
                           (case set-name
                             ((test) "")
                             ((csv) (sprintf "-csv-~A" (pathname-file (option 'csv #f))))
                             (else (sprintf "-~A" set-name)))
                           (if (and bands-given? (eq? set-name 'fresh))
                               (if node-bands "-bands" "-plain")
                               "")
                           (if live? "-live" "")
                           (if (= halt-threshold 0.5) "" (sprintf "-h~A" halt-threshold))
                           "." extension)))

(define (fmt x)
  (cond ((not x) "-")
        ((and (number? x) (inexact? x)) (/ (round (* 1000 x)) 1000))
        (else x)))

(printf "Evaluating ~A on ~A ~A puzzles (~A steps, ~A parameters)...~%" run-dir
        (length puzzles) set-name n-sup (if live? "live" "EMA"))

(define evaluation
  (sudoku-evaluate model puzzles vars: (if live? #f (trainer-eval-vars trainer)) trace?: #t
                   confidence?: #t halt-threshold: halt-threshold))

(define report (adaptive-thinking-report puzzles evaluation n-sup rules: rules))

(define halting (halting-report evaluation halt-threshold: halt-threshold))

(define training-puzzles
  (sudoku-dataset-puzzles (read-sudoku-dataset (run-file "train.cbor"))))

(define overlap (symmetry-class-overlap training-puzzles puzzles))

(define rows
  ;; Per puzzle: the report row with its trace summary.
  (map (lambda (row)
         (let ((i (alist-ref 'index row)))
           (append row
                   (trace-summary (list-ref puzzles i) (trace-of evaluation i))
                   `((seen-class? . ,(list-ref (alist-ref 'seen overlap) i))))))
       (alist-ref 'puzzles report)))

(define (group-means key)
  ;; Mean halting step and count of solved puzzles for each value of KEY.
  (let ((values (sort (delete-duplicates (map (lambda (r) (alist-ref key r)) rows)) <)))
    (map (lambda (v)
           (let ((group (filter (lambda (r) (= v (alist-ref key r))) rows)))
             (list v (length group)
                   (exact->inexact (mean (map (lambda (r) (alist-ref 'halt-step r)) group)))
                   (count (lambda (r) (alist-ref 'solved? r)) group))))
         values)))

(define (fmt-p x)
  ;; A p-value: three decimals, or two significant digits below 0.001.
  (cond ((not x) "-")
        ((>= x 0.001) (fmt x))
        ((zero? x) "0")
        (else (let* ((e (inexact->exact (floor (/ (log x) (log 10)))))
                     (m (/ (round (* 10 (/ x (expt 10.0 e)))) 10)))
                (sprintf "~Ae~A" m e)))))

(define by-band
  (halting-by-band rows (option 'bands (or node-bands '(1 2 3 5)))))

(define (pick-traces n)
  ;; Up to N puzzles that are hard for the network, distinct, each paired
  ;; with the reason it was picked: the latest first correct step, the
  ;; most revised cells, the wrong halt furthest from its first correct
  ;; step, a puzzle never answered correctly (the most revised of them)
  ;; and the most solver nodes.  Further picks alternate between the
  ;; most revised and the latest first correct step.
  (let* ((index (lambda (r) (alist-ref 'index r)))
         (first-correct (lambda (r) (alist-ref 'first-correct-step r)))
         (revised (lambda (r) (alist-ref 'revised-cells r)))
         (by (lambda (key rs) (sort rs (lambda (a b) (> (key a) (key b))))))
         (latest (by (lambda (r) (+ (* 1000 (or (first-correct r) 0)) (revised r)))
                     (filter first-correct rows)))
         (most-revised (by revised rows))
         (wrong-halts (by (lambda (r) (- (first-correct r) (alist-ref 'halt-step r)))
                          (filter (lambda (r) (and (first-correct r)
                                                   (< (alist-ref 'halt-step r) (first-correct r))))
                                  rows)))
         (unsolved (by revised (remove first-correct rows)))
         (most-nodes (by (lambda (r) (alist-ref 'nodes r)) rows))
         (candidates (append (list (cons 'latest-correct latest)
                                   (cons 'most-revised most-revised)
                                   (cons 'wrong-halt wrong-halts)
                                   (cons 'unsolved unsolved)
                                   (cons 'most-nodes most-nodes))
                             (append-map (lambda (k) (list (cons 'most-revised most-revised)
                                                           (cons 'latest-correct latest)))
                                         (iota n)))))
    (let loop ((cs candidates) (chosen '()))
      (if (or (null? cs) (= (length chosen) n))
          (reverse chosen)
          (let ((next (find (lambda (r) (not (any (lambda (c) (= (index (cdr c)) (index r)))
                                                  chosen)))
                            (cdar cs))))
            (loop (cdr cs) (if next (cons (cons (caar cs) next) chosen) chosen)))))))

(define picked (pick-traces (option 'traces 5)))

(define (pad-left s width)
  (if (< (string-length s) width)
      (string-append (make-string (- width (string-length s)) #\space) s)
      s))

(define (table-header names)
  (string-intersperse (map (lambda (n) (pad-left (->string n) 8)) names) "  "))

(define (table-cells values)
  ;; VALUES formatted and right-aligned under headers of at least 8
  ;; characters; exact fractions are shown as decimals.
  (string-intersperse
   (map (lambda (x) (pad-left (->string (fmt (if (and (exact? x) (not (integer? x)))
                                                  (exact->inexact x)
                                                  x)))
                              8))
        values)
   "  "))

(define (table-line keys row)
  ;; The values of ROW under KEYS, aligned with (table-header KEYS).
  (let ((widths (map (lambda (k) (max 8 (string-length (symbol->string k)))) keys)))
    (string-intersperse
     (map (lambda (k w) (pad-left (->string (fmt (alist-ref k row))) w)) keys widths)
     "  ")))

(define (write-halting port)
  (let ((p (lambda (fmt-string . xs) (apply fprintf port fmt-string xs)))
        (step-keys '(step count solved halting mean-p precision recall auc auc-low auc-high))
        (threshold-keys '(threshold exact-accuracy mean-halt-step wrong-halts recoverable))
        (calibration (alist-ref 'calibration halting))
        (wrong (alist-ref 'wrong-halts halting)))
    (p "~%Halting (p = sigmoid(q); a puzzle halts at the first step with p > ~A)~%"
       halt-threshold)
    (p "  The head as a classifier of solved answers, per step (precision and~%")
    (p "  recall of q > 0, i.e. p > 0.5; ROC area of p with its 95% interval):~%")
    (p "    ~A~%" (table-header step-keys))
    (for-each (lambda (row) (p "    ~A~%" (table-line step-keys row)))
              (alist-ref 'steps halting))
    (p "  Halting at the first step with p > threshold (wrong halts: halted~%")
    (p "  while not solved; recoverable: of these, solved at a later step):~%")
    (p "    ~A~%" (table-header threshold-keys))
    (for-each (lambda (row) (p "    ~A~%" (table-line threshold-keys row)))
              (alist-ref 'thresholds halting))
    (p "  Calibration over all (step, puzzle) pairs: Brier ~A, expected calibration error ~A~%"
       (fmt (alist-ref 'brier calibration)) (fmt (alist-ref 'ece calibration)))
    (p "    ~A~%" (table-header '(low high count mean-p observed)))
    (for-each (lambda (row) (p "    ~A~%" (table-cells row)))
              (alist-ref 'table calibration))
    (p "  Wrong halts at p > ~A: ~A~%" halt-threshold (length wrong))
    (for-each (lambda (w)
                (p "    puzzle ~A: halts at step ~A with q ~A (p ~A); first solved at step ~A~%"
                   (alist-ref 'index w) (alist-ref 'step w) (fmt (alist-ref 'q w))
                   (fmt (alist-ref 'p w)) (fmt (alist-ref 'first-solved w))))
              (take wrong (min 20 (length wrong))))
    (when (> (length wrong) 20)
      (p "    ... and ~A more (see halting.tsv)~%" (- (length wrong) 20)))))

(define (write-classes port)
  (let* ((p (lambda (fmt-string . xs) (apply fprintf port fmt-string xs)))
         (seen (filter (lambda (r) (alist-ref 'seen-class? r)) rows))
         (unseen (remove (lambda (r) (alist-ref 'seen-class? r)) rows))
         (solved (lambda (rs) (count (lambda (r) (alist-ref 'solved? r)) rs))))
    (p "~%Symmetry classes (digit relabelling, row, band, column and stack~%")
    (p "permutations, transposition for square boxes)~%")
    (p "  training puzzles: ~A classes; these puzzles: ~A classes, ~A of them in training~%"
       (alist-ref 'training-classes overlap) (alist-ref 'classes overlap)
       (alist-ref 'shared-classes overlap))
    (p "  puzzles whose class occurs in training: ~A of ~A~%"
       (alist-ref 'in-training overlap) (length rows))
    (p "  solved after all steps: ~A of ~A in a training class, ~A of ~A in a new class~%"
       (solved seen) (length seen) (solved unseen) (length unseen))))

(define (write-report port)
  (let ((p (lambda (fmt-string . xs) (apply fprintf port fmt-string xs))))
    (p "Run ~A, checkpoint after ~A optimizer steps~%" run-dir (trainer-step trainer))
    (p "~A ~A puzzles, ~A supervision steps, ~A parameters, halting at p > ~A~%~%"
       (length puzzles)
       (case set-name ((train) "training") ((fresh) "new") ((csv) (sprintf "~A" (option (quote csv) #f))) (else "held-out"))
       n-sup (if live? "live" "EMA") halt-threshold)
    (p "Accuracy~%")
    (for-each (lambda (key)
                (p "  ~A: ~A~%" key (fmt (alist-ref key evaluation))))
              '(cell-accuracy exact-accuracy halted-exact-accuracy mean-halt-step))
    (p "  exact accuracy after each step: ~A~%~%"
       (map fmt (alist-ref 'step-exact-accuracy evaluation)))
    (p "Adaptive thinking (halting step N_sup + 1 = ~A when never halted)~%" (+ n-sup 1))
    (p "  halted ~A of ~A, solved ~A~%"
       (alist-ref 'halted report) (alist-ref 'count report) (alist-ref 'solved report))
    (p "  Spearman rho of the halting step with (all puzzles / solved only):~%")
    (for-each (lambda (m)
                (p "    ~A: ~A / ~A~%" m
                   (fmt (alist-ref m (alist-ref 'rho report)))
                   (fmt (alist-ref m (alist-ref 'rho-solved report)))))
              '(nodes updates guesses blanks))
    (for-each (lambda (key)
                (p "  by ~A (value, puzzles, mean halting step, solved):~%" key)
                (for-each (lambda (g) (p "    ~A~%" (map fmt g))) (group-means key)))
              '(blanks nodes))
    (p "  by band of nodes (later: probability of halting later than a puzzle~%")
    (p "  of the first band, ties counting 1/2; p: one-sided Mann-Whitney test):~%")
    (p "    ~A~%" (table-header '(low high count solved mean-halt-step later p)))
    (for-each (lambda (row)
                (p "    ~A~%" (table-line '(low high count solved mean-halt-step later p)
                                          (alist-update 'p (fmt-p (alist-ref 'p row)) row))))
              by-band)
    (write-halting port)
    (write-classes port)
    (p "~%Reasoning traces~%")
    (for-each (lambda (pick)
                (let* ((row (cdr pick)) (i (alist-ref 'index row)))
                  (p "~%Puzzle ~A (~A): ~A blanks, ~A nodes, ~A updates; halts at step ~A; first correct at step ~A; ~A revised cells~%~%"
                     i (car pick) (alist-ref 'blanks row) (alist-ref 'nodes row) (alist-ref 'updates row)
                     (alist-ref 'halt-step row) (fmt (alist-ref 'first-correct-step row))
                     (alist-ref 'revised-cells row))
                  (p "~A~%" (render-trace (list-ref puzzles i) (trace-of evaluation i)))))
              picked)))

(call-with-output-file (output-file "report" "txt") write-report)

(call-with-output-file (output-file "puzzles" "tsv")
  (lambda (port)
    (let ((write-records (writer port delimiter: #\tab)))
      (write-records '("index" "halt-step" "solved" "nodes" "updates" "guesses" "blanks"
                       "first-correct-step" "revised-cells" "seen-class"))
      (for-each (lambda (r)
                  (write-records
                   (map (lambda (k) (->string (let ((v (alist-ref k r)))
                                                (cond ((eq? v #t) 1)
                                                      ((not v) (if (memq k '(solved? seen-class?))
                                                                   0
                                                                   "NA"))
                                                      (else v)))))
                        '(index halt-step solved? nodes updates guesses blanks
                                first-correct-step revised-cells seen-class?))))
                rows))))

(call-with-output-file (output-file "halting" "tsv")
  (lambda (port)
    (let ((write-records (writer port delimiter: #\tab))
          (halts (alist-ref 'halt-steps evaluation)))
      (write-records '("index" "step" "q" "p" "solved" "halted-here"))
      (for-each (lambda (s qs ys)
                  (for-each (lambda (i q y h)
                              (write-records
                               (list (->string i) (->string s) (->string q)
                                     (->string (/ 1.0 (+ 1.0 (exp (- q)))))
                                     (if y "1" "0")
                                     (if (eqv? h s) "1" "0"))))
                            (iota (length qs)) qs ys halts))
                (iota n-sup 1)
                (alist-ref 'halt-logits evaluation)
                (alist-ref 'step-solved evaluation)))))

(call-with-output-file (output-file "traces" "tsv")
  (lambda (port)
    ;; One line per cell, step and picked puzzle.
    (let ((write-records (writer port delimiter: #\tab))
          (logits (alist-ref 'halt-logits evaluation))
          (confidence (alist-ref 'confidence evaluation)))
      (write-records '("index" "pick" "step" "row" "col" "given" "solution" "predicted"
                       "confidence" "wrong" "changed" "halt-p" "halted-here"))
      (for-each
       (lambda (pick)
         (let* ((i (alist-ref 'index (cdr pick)))
                (puzzle (list-ref puzzles i))
                (k (sudoku-shape-size (sudoku-puzzle-shape puzzle)))
                (givens (sudoku-grid->tokens (sudoku-puzzle-grid puzzle)))
                (solution (sudoku-grid->tokens (sudoku-puzzle-solution puzzle)))
                (steps (trace-of evaluation i))
                (halt (list-ref (alist-ref 'halt-steps evaluation) i)))
           (for-each
            (lambda (s tokens previous)
              (let ((q (list-ref (list-ref logits (- s 1)) i))
                    (cs (list-ref (list-ref confidence (- s 1)) i)))
                (for-each
                 (lambda (c g d t conf old)
                   (write-records
                    (map ->string
                         (list i (car pick) s (quotient c k) (remainder c k) g d t conf
                               (if (and (zero? g) (not (= t d))) 1 0)
                               (if (and (zero? g) old (not (= t old))) 1 0)
                               (/ 1.0 (+ 1.0 (exp (- q))))
                               (if (eqv? halt s) 1 0)))))
                 (iota (* k k)) givens solution tokens cs
                 (if previous previous (make-list (* k k) #f)))))
            (iota n-sup 1) steps (cons #f (drop-right steps 1)))))
       picked))))

(write-report (current-output-port))

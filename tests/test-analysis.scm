;;;; test-analysis.scm
;;;;
;;;; Tests for the analysis tools (nanograd-trm-analysis): ranks and
;;;; correlation coefficients, halting steps, difficulty measures, halting
;;;; steps by band of difficulty, the adaptive-thinking report on a
;;;; hand-made evaluation, and trace summaries and pictures.

(import scheme
        (chicken base)
        (chicken condition)
        (chicken format)
        (chicken string)
        (srfi 1)
        test
        (only nanograd-spec make-rng)
        nanograd-trm
        nanograd-trm-train
        nanograd-trm-sudoku
        nanograd-trm-analysis)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

(define (match-p ps)
  ;; True when PS is #f followed by probabilities in (0, 1].
  (and (not (car ps))
       (every (lambda (p) (and (real? p) (< 0 p) (<= p 1))) (cdr ps))))

(define (string-trim-right s)
  (let loop ((n (string-length s)))
    (if (and (> n 0) (char=? (string-ref s (- n 1)) #\space))
        (loop (- n 1))
        (substring s 0 n))))

(define (close? a b) (< (abs (- a b)) 1e-12))

(define (grid str) (string->sudoku-grid shape-4x4 str))

;; A 4x4 puzzle with 11 blanks and its solution 1234 3412 2143 4321.
(define puzzle
  (make-sudoku-puzzle (grid "1... .4.. ..4. .3.1") (grid "1234 3412 2143 4321")))

(define solution-tokens (sudoku-grid->tokens (sudoku-puzzle-solution puzzle)))

(define (with-cells tokens changes)
  ;; TOKENS with the cells of CHANGES, a list of (index . token), replaced.
  (map (lambda (t i) (let ((c (assv i changes))) (if c (cdr c) t)))
       tokens (iota (length tokens))))

;; Predictions over three steps: cells 1 and 2 (blanks, solution 2 and 3)
;; start wrong; cell 1 is fixed at step 2 and cell 2 at step 3.
(define steps
  (list (with-cells solution-tokens '((1 . 3) (2 . 2)))
        (with-cells solution-tokens '((2 . 2)))
        solution-tokens))

;;; ==================================================================
;;; Statistics
;;; ==================================================================

(test-group "Correlation"
  (test-assert "perfect positive" (close? 1.0 (pearson-r '(1 2 3) '(2 4 6))))
  (test-assert "perfect negative" (close? -1.0 (pearson-r '(1 2 3) '(3 2 1))))
  (test "constant list: undefined" #f (pearson-r '(1 2 3) '(5 5 5)))
  (test "one pair: undefined" #f (pearson-r '(1) '(2)))
  (test-assert "lists of different lengths" (raises? (lambda () (pearson-r '(1 2) '(1)))))
  (test-assert "Spearman: monotone but not linear" (close? 1.0 (spearman-rho '(1 2 3 4) '(1 4 9 16))))
  ;; Rank differences -2 -1 0 1 2 against -1 -2 1 0 2: 8 / sqrt(10 * 10).
  (test-assert "Spearman: worked example" (close? 0.8 (spearman-rho '(1 2 3 4 5) '(2 1 4 3 5))))
  (test-assert "Spearman with ties"
               (close? (pearson-r '(1 5/2 5/2 4) '(1 2 3 4))
                       (spearman-rho '(10 20 20 30) '(1 2 3 4))))
  (test "mean" 5/2 (mean '(1 2 3 4))))

;;; ==================================================================
;;; Adaptive thinking
;;; ==================================================================

(test-group "Halting steps and difficulty"
  (test "no halt counts as N_sup + 1" '(1 5 3) (halt-step-values '(1 #f 3) 4))
  (let ((d (sudoku-difficulty puzzle)))
    (test "measures" '(nodes updates guesses blanks) (map car d))
    (test "blanks" 11 (alist-ref 'blanks d))
    (test "nodes as from the solver"
          (let-values (((s n) (sudoku-solve (sudoku-puzzle-grid puzzle)))) n)
          (alist-ref 'nodes d))))

(test-group "Halting steps by band"
  (let* ((row (lambda (nodes step) `((nodes . ,nodes) (halt-step . ,step) (solved? . #t))))
         (rows (list (row 1 1) (row 1 1) (row 1 2) (row 2 2) (row 2 3) (row 5 3)))
         (bands (halting-by-band rows '(1 2 3)))
         (field (lambda (key) (map (lambda (b) (alist-ref key b)) bands))))
    (test "bands" '((1 . 1) (2 . 2) (3 . #f))
          (map (lambda (b) (cons (alist-ref 'low b) (alist-ref 'high b))) bands))
    (test "counts" '(3 2 1) (field 'count))
    (test "solved" '(3 2 1) (field 'solved))
    (test "mean halting steps" (list (/ 4. 3) 2.5 3.0) (field 'mean-halt-step))
    ;; Band 2 against band 1: 2 > 1, 2 > 1, 2 = 2, 3 > 1, 3 > 1, 3 > 2,
    ;; so U = 5.5 of 6 pairs; band 3: 3 is later than all three.
    (test "later: U over pairs" (list #f (/ 5.5 6) 1.0) (field 'later))
    (test-assert "p-values for the later bands only"
                 (match-p (field 'p))))
  (let* ((row (lambda (nodes step) `((nodes . ,nodes) (halt-step . ,step) (solved? . #f))))
         (rows (list (row 1 1) (row 2 2) (row 5 3)))
         (lows (lambda (bands) (map (lambda (b) (alist-ref 'low b))
                                    (halting-by-band rows bands)))))
    (test "empty bands are left out" '(1 2 5) (lows '(1 2 3 4 5)))
    (test "rows below the first bound are left out" '(2 5) (lows '(2 5)))
    (test "solved counts" '(0) (map (lambda (b) (alist-ref 'solved b))
                                    (halting-by-band rows '(1))))))

(test-group "Adaptive-thinking report"
  (let* ((puzzles (sudoku-dataset-puzzles (generate-sudoku-dataset shape-4x4 4 seed: 3)))
         (solutions (map (lambda (p) (sudoku-grid->tokens (sudoku-puzzle-solution p))) puzzles))
         ;; Puzzle 3 ends wrong in its first cell.
         (final (append (take solutions 3)
                        (list (cons (+ 1 (modulo (car (last solutions)) 4))
                                    (cdr (last solutions))))))
         (evaluation `((halt-steps . (2 1 #f 3))
                       (trace . (,solutions ,final))))
         (report (adaptive-thinking-report puzzles evaluation 4))
         (halts '(2 1 5 3)))
    (test "count" 4 (alist-ref 'count report))
    (test "halted" 3 (alist-ref 'halted report))
    (test "solved" 3 (alist-ref 'solved report))
    (test-assert "mean halt step" (close? 2.75 (alist-ref 'mean-halt-step report)))
    (test "halting steps per puzzle" halts
          (map (lambda (r) (alist-ref 'halt-step r)) (alist-ref 'puzzles report)))
    (test "solved per puzzle" '(#t #t #t #f)
          (map (lambda (r) (alist-ref 'solved? r)) (alist-ref 'puzzles report)))
    (test "correlation with the blanks"
          (spearman-rho halts (map (lambda (p) (- 16 (sudoku-puzzle-givens p))) puzzles))
          (alist-ref 'blanks (alist-ref 'rho report)))
    (test "correlation with the updates"
          (spearman-rho halts (map (lambda (p) (alist-ref 'updates (sudoku-difficulty p)))
                                   puzzles))
          (alist-ref 'updates (alist-ref 'rho report)))
    (test "correlation over the solved puzzles"
          (spearman-rho (take halts 3)
                        (map (lambda (p) (alist-ref 'updates (sudoku-difficulty p)))
                             (take puzzles 3)))
          (alist-ref 'updates (alist-ref 'rho-solved report)))
    (test-assert "an evaluation without a trace"
                 (raises? (lambda () (adaptive-thinking-report
                                      puzzles '((halt-steps . (1 1 1 1)) (trace . #f)) 4))))))

;;; ==================================================================
;;; Traces
;;; ==================================================================

(test-group "Trace of one puzzle"
  (let ((evaluation `((trace . (((1 2) (3 4)) ((5 6) (7 8)))))))
    (test "puzzle 1 over the steps" '((3 4) (7 8)) (trace-of evaluation 1))))

(test-group "Trace summary"
  (let ((s (trace-summary puzzle steps)))
    (test "errors per step" '(2 1 0) (alist-ref 'errors s))
    (test "first correct step" 3 (alist-ref 'first-correct-step s))
    (test "changes per step" '(1 1) (alist-ref 'changes s))
    (test "revised cells" 2 (alist-ref 'revised-cells s)))
  (test "never correct" #f
        (alist-ref 'first-correct-step (trace-summary puzzle (take steps 2))))
  (test "given cells do not count"
        '(0)
        (alist-ref 'errors (trace-summary puzzle (list (with-cells solution-tokens '((0 . 4))))))))

(test-group "Trace picture"
  (let* ((picture (render-trace puzzle steps per-row: 3))
         (lines (string-split picture "\n" #t)))
    (test-assert "panel titles"
                 (every (lambda (t) (substring-index t picture))
                        '("givens" "solution" "step 1 (2 wrong)" "step 2 (1 wrong)"
                          "step 3 (0 wrong)")))
    (test "two rows of panels: title, 4 rows and a band line each, and a blank line"
          (+ 6 1 6) (length lines))
    (test "first row of the first panels: givens, solution, step 1"
          "1 . |. .           1 2 |3 4           1 3!|2!4"
          (string-trim-right (cadr lines)))
    (test "step 2 marks the corrected cell"
          "1 2*|2!4"
          (string-trim-right (substring (list-ref lines 8) 0 8)))))

(test-group "Evaluation in chunks"
  (let* ((puzzles (sudoku-dataset-puzzles (generate-sudoku-dataset shape-4x4 5 seed: 4)))
         (model (make-trm (make-trm-config 5 16 hidden-dim: 8 n-layers: 1 n: 2 T: 2 n-sup: 3
                                           multiple-of: 8 dtype: 'f64)
                          rng: (make-rng 5)))
         (whole (trm-evaluate model (map sudoku-puzzle->trm-example puzzles) trace?: #t))
         (one (sudoku-evaluate model puzzles trace?: #t))
         (chunked (sudoku-evaluate model puzzles chunk: 2 trace?: #t)))
    (test "count" 5 (alist-ref 'count one))
    (test "same trace as trm-evaluate" (alist-ref 'trace whole) (alist-ref 'trace one))
    (test "same halting steps as trm-evaluate"
          (alist-ref 'halt-steps whole) (alist-ref 'halt-steps one))
    (for-each (lambda (key)
                (test-assert (sprintf "~A as from trm-evaluate" key)
                             (close? (alist-ref key whole) (alist-ref key one))))
              '(cell-accuracy exact-accuracy halted-exact-accuracy))
    (test "steps" 3 (length (alist-ref 'step-exact-accuracy one)))
    (test "chunks do not change the result" one chunked)
    (test "no confidence unless asked" #f (alist-ref 'confidence one))
    (let ((whole (trm-evaluate model (map sudoku-puzzle->trm-example puzzles) confidence?: #t))
          (chunked (sudoku-evaluate model puzzles chunk: 2 confidence?: #t)))
      (test "chunked confidence as from trm-evaluate"
            (alist-ref 'confidence whole) (alist-ref 'confidence chunked)))
    (test "no trace unless asked" #f
          (alist-ref 'trace (sudoku-evaluate model puzzles chunk: 2)))
    (test "same halting logits as trm-evaluate"
          (alist-ref 'halt-logits whole) (alist-ref 'halt-logits chunked))
    (test "solved flags agree with the exact accuracy per step"
          (alist-ref 'step-exact-accuracy one)
          (map (lambda (ys) (exact->inexact (/ (count identity ys) 5)))
               (alist-ref 'step-solved one)))))

;;; ==================================================================
;;; Halting
;;; ==================================================================

(define (sigmoid q) (/ 1.0 (+ 1.0 (exp (- q)))))

;; Four problems over three steps.  Problem 0 halts at step 1 solved;
;; problem 1 halts at step 1 (q = 2) while wrong and is solved at step 3;
;; problem 2 halts at step 2 solved; problem 3 never halts or is solved.
(define halting-evaluation
  '((halt-logits . ((2.0 2.0 -1.0 -3.0) (3.0 2.0 1.0 -2.0) (3.0 3.0 2.0 -1.0)))
    (step-solved . ((#t #f #f #f) (#t #f #t #f) (#t #t #t #f)))))

(test-group "Halting report"
  (let* ((r (halting-report halting-evaluation thresholds: '(0.5 0.9)))
         (steps (alist-ref 'steps r))
         (step (lambda (s key) (alist-ref key (list-ref steps (- s 1)))))
         (rows (alist-ref 'thresholds r))
         (row (lambda (i key) (alist-ref key (list-ref rows i)))))
    (test "count" 4 (alist-ref 'count r))
    (test "one row per step" '(1 2 3) (map (lambda (row) (alist-ref 'step row)) steps))
    (test "fraction solved per step" '(0.25 0.5 0.75) (map (lambda (s) (step s 'solved)) '(1 2 3)))
    (test "fraction halting per step" '(0.5 0.75 0.75) (map (lambda (s) (step s 'halting)) '(1 2 3)))
    ;; Step 1: halting predicts problems 0 and 1, only 0 is solved.
    (test "precision per step" '(0.5 0.6666666666666666 1.0)
          (map (lambda (s) (step s 'precision)) '(1 2 3)))
    (test "recall per step" '(1.0 1.0 1.0) (map (lambda (s) (step s 'recall)) '(1 2 3)))
    ;; Step 1: the solved problem ties problem 1 and beats 2 and 3: 2.5/3.
    ;; Step 2: of the pairs (solved, wrong), 0.95 beats 0.88 and 0.12,
    ;; 0.73 beats only 0.12: 3/4.
    (test-assert "ROC area per step"
                 (every (lambda (s expected) (< (abs (- (step s 'auc) expected)) 1e-12))
                        '(1 2 3) '(0.8333333333333334 0.75 1.0)))
    (test-assert "the interval holds the area"
                 (every (lambda (s) (<= (step s 'auc-low) (step s 'auc) (step s 'auc-high)))
                        '(1 2 3)))
    (test "threshold 0.5: the model's own rule" '(0.5 0.5 2.0 1 1)
          (map (lambda (k) (row 0 k))
               '(threshold exact-accuracy mean-halt-step wrong-halts recoverable)))
    ;; With p > 0.9: problem 0 halts at 2, problem 1 at 3, problems 2 and 3
    ;; never (both counted at the last step, 2 solved there).
    (test "threshold 0.9 removes the wrong halt" '(0.9 0.75 3.25 0 0)
          (map (lambda (k) (row 1 k))
               '(threshold exact-accuracy mean-halt-step wrong-halts recoverable)))
    (let ((w (alist-ref 'wrong-halts r)))
      (test "one wrong halt" 1 (length w))
      (test "its problem, step and first solved step" '(1 1 3)
            (map (lambda (k) (alist-ref k (car w))) '(index step first-solved)))
      (test-assert "its probability" (< (abs (- (alist-ref 'p (car w)) (sigmoid 2.0))) 1e-12)))
    (let* ((calibration (alist-ref 'calibration r))
           (ps (map sigmoid (append-map identity (alist-ref 'halt-logits halting-evaluation))))
           (ys (append-map identity (alist-ref 'step-solved halting-evaluation))))
      (test "calibration bins cover every pair" 12
            (apply + (map third (alist-ref 'table calibration))))
      (test-assert "Brier score"
                   (< (abs (- (alist-ref 'brier calibration)
                              (/ (apply + (map (lambda (p y) (expt (- p (if y 1 0)) 2)) ps ys))
                                 12)))
                      1e-12))
      (test-assert "expected calibration error in [0, 1]"
                   (<= 0 (alist-ref 'ece calibration) 1))))
  (let ((strict (halting-report halting-evaluation thresholds: '(0.9) halt-threshold: 0.9)))
    (test "no wrong halt at p > 0.9" '() (alist-ref 'wrong-halts strict)))
  (test-assert "an evaluation without halting logits"
               (raises? (lambda () (halting-report '((halt-steps . (1)))))))
  (let* ((puzzles (sudoku-dataset-puzzles (generate-sudoku-dataset shape-4x4 3 seed: 4)))
         (model (make-trm (make-trm-config 5 16 hidden-dim: 8 n-layers: 1 n: 2 T: 2 n-sup: 2
                                           multiple-of: 8 dtype: 'f64)
                          rng: (make-rng 5)))
         (evaluation (sudoku-evaluate model puzzles))
         (r (halting-report evaluation)))
    (test "threshold 0.5 reproduces the halted exact accuracy"
          (alist-ref 'halted-exact-accuracy evaluation)
          (alist-ref 'exact-accuracy (car (alist-ref 'thresholds r))))
    (let ((strict (sudoku-evaluate model puzzles halt-threshold: 0.9)))
      (test "a threshold row reproduces the evaluation at that threshold"
            (alist-ref 'halted-exact-accuracy strict)
            (alist-ref 'exact-accuracy
                       (car (alist-ref 'thresholds (halting-report strict thresholds: '(0.9)))))))))

;;; ==================================================================
;;; Symmetry classes
;;; ==================================================================

(test-group "Symmetry class overlap"
  (let* ((rng (make-rng 31))
         (training (sudoku-dataset-puzzles (generate-sudoku-dataset shape-4x4 3 seed: 7)))
         (variants (map (lambda (p) (sudoku-transform-puzzle (random-sudoku-transform shape-4x4 rng) p))
                        training))
         (other (make-sudoku-puzzle (grid "1... .4.. ..4. .3.1") (grid "1234 3412 2143 4321")))
         (known? (any (lambda (p) (sudoku-equivalent? (sudoku-puzzle-grid p) (sudoku-puzzle-grid other)))
                      training))
         (r (symmetry-class-overlap training (append variants (list other)))))
    (test-assert "the training classes are counted" (<= 1 (alist-ref 'training-classes r) 3))
    (test "variants of training puzzles are seen" '(#t #t #t) (take (alist-ref 'seen r) 3))
    (test "another puzzle is seen only if equivalent to one" known? (last (alist-ref 'seen r)))
    (test "puzzles in a training class" (if known? 4 3) (alist-ref 'in-training r))
    (test "classes of the puzzles"
          (+ (alist-ref 'training-classes r) (if known? 0 1))
          (alist-ref 'classes r))))

(test-exit)

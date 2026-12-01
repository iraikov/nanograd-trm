;;;; example-sudoku.scm - using the nanograd-trm-sudoku module
;;;
;;; Walks through the Sudoku data module: solving a puzzle given as
;;; text, generating a reproducible dataset with difficulty metadata,
;;; augmenting puzzles, encoding them as tokens and training examples,
;;; saving and loading a dataset file, reading puzzles from CSV, and
;;; finally feeding augmented 4x4 puzzles to a small TRM for a few
;;; training batches.
;;;
;;; Usage (after chicken-install in the project directory):
;;;
;;;   csi -s examples/example-sudoku.scm
;;;   csi -s examples/example-sudoku.scm path/to/sudoku-extreme.csv
;;;
;;; With a file argument, the CSV section reads the first puzzles of that
;;; file (9x9, columns 'question' and 'answer'); otherwise it writes and
;;; reads a small CSV file of its own.

(import scheme
        (chicken base)
        (chicken file)
        (chicken format)
        (chicken process-context)
        (chicken sort)
        (srfi 1)
        nanograd-spec
        nanograd-trm
        nanograd-trm-train
        nanograd-trm-sudoku)

(define (section title)
  (printf "~%==== ~A ====~%~%" title))

(define (show-grid g)
  (printf "~A~%~%" (sudoku-grid->string g)))

(define (histogram xs)
  ;; Pairs (value . count) in increasing order of value.
  (map (lambda (x) (cons x (count (lambda (y) (= x y)) xs)))
       (delete-duplicates (sort xs <))))

;;; ==================================================================
;;; 1. Solving a puzzle
;;; ==================================================================

(section "Solving a 9x9 puzzle")

;; Any characters other than digits, '.' and '0' are skipped, so the
;; grid can be written with spaces and box separators.
(define classic
  (string->sudoku-grid shape-9x9
                       "53..7.... 6..195... .98....6.
                        8...6...3 4..8.3..1 7...2...6
                        .6....28. ...419..5 ....8..79"))

(show-grid classic)
(let-values (((solution nodes) (sudoku-solve classic)))
  (printf "Solved with naked singles in ~A search node(s):~%~%" nodes)
  (show-grid solution))
(let-values (((solution nodes) (sudoku-solve classic rules: 'hidden)))
  (printf "With hidden singles as well: ~A node(s).~%" nodes))
;; The solver searches an exact cover problem.  Its full counts include
;; the forced moves (states) and the placements ruled out (updates),
;; which separate puzzles that all take one node.
(printf "Search counts: ~S~%" (sudoku-solve-stats classic))
(let-values (((n nodes) (sudoku-count-solutions classic limit: 2)))
  (printf "Solutions (counting up to 2): ~A; unique: ~A~%" n (sudoku-unique? classic)))
(let-values (((n nodes) (sudoku-count-solutions (make-empty-sudoku-grid shape-4x4)
                                                limit: 1000)))
  (printf "Complete 4x4 grids: ~A~%" n))

;;; ==================================================================
;;; 2. Generating a dataset
;;; ==================================================================

(section "Generating 6x6 Shidoku puzzles")

;; The seed and the settings determine the dataset completely.  Cells
;; are removed down to min-givens (0: as far as uniqueness allows), and
;; puzzles outside the node band are drawn again.
(define shidoku
  (generate-sudoku-dataset shape-6x6 40 seed: 2026 min-nodes: 1 max-nodes: 10))

(define first-puzzle (car (sudoku-dataset-puzzles shidoku)))

(printf "~A puzzles, settings:~%  ~S~%~%"
        (sudoku-dataset-size shidoku) (sudoku-dataset-settings shidoku))
(printf "Givens (value . count): ~S~%"
        (histogram (map sudoku-puzzle-givens (sudoku-dataset-puzzles shidoku))))
(printf "Search nodes (value . count): ~S~%~%"
        (histogram (map sudoku-puzzle-nodes (sudoku-dataset-puzzles shidoku))))
(printf "First puzzle (~A givens, ~A nodes) and its solution:~%~%"
        (sudoku-puzzle-givens first-puzzle) (sudoku-puzzle-nodes first-puzzle))
(show-grid (sudoku-puzzle-grid first-puzzle))
(show-grid (sudoku-puzzle-solution first-puzzle))

;; A harder band: only puzzles that need at least 3 search nodes.
(let ((hard (generate-sudoku-dataset shape-6x6 5 seed: 7 min-nodes: 3)))
  (printf "Puzzles with at least 3 nodes: ~S~%"
          (map sudoku-puzzle-nodes (sudoku-dataset-puzzles hard))))

;;; ==================================================================
;;; 3. Augmentation
;;; ==================================================================

(section "Augmenting a puzzle")

;; A random transformation relabels the digits and permutes rows within
;; bands, bands, columns within stacks and stacks (and transposes, when
;; the boxes are square).  Puzzle and solution get the same transform.
(let* ((rng (make-rng 1))
       (tf (random-sudoku-transform shape-6x6 rng))
       (augmented (sudoku-transform-puzzle tf first-puzzle)))
  (printf "Transformed puzzle (~A nodes) and solution:~%~%" (sudoku-puzzle-nodes augmented))
  (show-grid (sudoku-puzzle-grid augmented))
  (show-grid (sudoku-puzzle-solution augmented))
  (printf "Still unique: ~A~%" (sudoku-unique? (sudoku-puzzle-grid augmented))))

;; A transformation can also be given explicitly: swap the two rows of
;; the first band and relabel 1 <-> 2.
(let ((tf (make-sudoku-transform shape-6x6 rows: '(1 0 2 3 4 5) digits: '(2 1 3 4 5 6))))
  (printf "~%Explicit transform of the solution:~%~%")
  (show-grid (sudoku-transform-grid tf (sudoku-puzzle-solution first-puzzle))))

;;; ==================================================================
;;; 4. Tokens and training examples
;;; ==================================================================

(section "Tokens and training examples")

(let ((e (sudoku-puzzle->trm-example first-puzzle)))
  (printf "Vocabulary size ~A, sequence length ~A~%"
          (sudoku-vocab-size shape-6x6) (sudoku-shape-cells shape-6x6))
  (printf "tokens  ~S~%" (trm-example-tokens e))
  (printf "targets ~S~%" (trm-example-targets e))
  (printf "mask    ~S~%" (trm-example-mask e)))

;;; ==================================================================
;;; 5. Dataset files
;;; ==================================================================

(section "Saving and loading a dataset")

(let ((file (create-temporary-file "cbor")))
  (write-sudoku-dataset file shidoku)
  (let ((loaded (read-sudoku-dataset file)))
    (printf "Wrote and read ~A puzzles; identical: ~A~%"
            (sudoku-dataset-size loaded)
            (every (lambda (a b)
                     (and (sudoku-grid=? (sudoku-puzzle-grid a) (sudoku-puzzle-grid b))
                          (sudoku-grid=? (sudoku-puzzle-solution a) (sudoku-puzzle-solution b))
                          (eqv? (sudoku-puzzle-nodes a) (sudoku-puzzle-nodes b))))
                   (sudoku-dataset-puzzles shidoku) (sudoku-dataset-puzzles loaded))))
  (delete-file* file))

;;; ==================================================================
;;; 6. Reading puzzles from CSV
;;; ==================================================================

(section "Reading puzzles from CSV")

(define (write-sample-csv file)
  ;; Two puzzles in the Sudoku-Extreme layout; the second has its
  ;; question in quotes, as a CSV writer may produce.
  (with-output-to-file file
    (lambda ()
      (printf "source,question,answer,rating~%")
      (printf "classic,~A,~A,0~%"
              (apply string-append (map number->string (sudoku-grid->list classic)))
              "534678912672195348198342567859761423426853791713924856961537284287419635345286179")
      (printf "quoted,\"~A\",~A,0~%"
              "53467891267219534819834256785976142342685379171392485696153728428741963534528617."
              "534678912672195348198342567859761423426853791713924856961537284287419635345286179"))))

(let* ((args (command-line-arguments))
       (file (if (pair? args) (car args) (create-temporary-file "csv"))))
  (unless (pair? args) (write-sample-csv file))
  (let ((d (read-sudoku-csv file shape-9x9 limit: 5 measure?: #t)))
    (printf "Read ~A puzzle(s) from ~A~%" (sudoku-dataset-size d) file)
    (for-each (lambda (p)
                (printf "  ~A givens, ~A nodes~%"
                        (sudoku-puzzle-givens p) (sudoku-puzzle-nodes p)))
              (sudoku-dataset-puzzles d)))
  (unless (pair? args) (delete-file* file)))

;;; ==================================================================
;;; 7. Training a small TRM on augmented 4x4 puzzles
;;; ==================================================================

(section "A few training batches on 4x4 puzzles")

;; A small model: D = 32, one mixer block, n = 2, T = 2, two supervision
;; steps.  Each batch draws 16 training puzzles and gives each a fresh
;; random transformation, so the model rarely sees the same grid twice.
;; A few batches only show the loss going down; learning 4x4 well takes
;; far longer.
(let* ((train (sudoku-dataset-puzzles (generate-sudoku-dataset shape-4x4 64 seed: 1)))
       (test (sudoku-dataset->trm-examples (generate-sudoku-dataset shape-4x4 16 seed: 2)))
       (config (make-trm-config (sudoku-vocab-size shape-4x4) (sudoku-shape-cells shape-4x4)
                                hidden-dim: 32 n-layers: 1 n: 2 T: 2 n-sup: 2
                                multiple-of: 8 dtype: 'f32))
       (model (make-trm config rng: (make-rng 3)))
       (trainer (make-trm-trainer model learning-rate: 3e-3 weight-decay: 0.0
                                  warmup-steps: 5 ema-decay: 0.95))
       (rng (make-rng 4))
       (augmented-batch
        (lambda (b)
          (map (lambda (i)
                 (sudoku-puzzle->trm-example
                  (sudoku-transform-puzzle (random-sudoku-transform shape-4x4 rng)
                                           (list-ref train (modulo (+ (* b 16) i) 64)))))
               (iota 16)))))
  (do ((b 0 (+ b 1))) ((= b 20))
    (let* ((records (trm-train-batch! trainer (augmented-batch b)))
           (last-step (last records)))
      (when (zero? (modulo b 5))
        (printf "batch ~A: ~A supervision step(s), loss ~A, cell accuracy ~A~%"
                b (length records)
                (alist-ref 'loss last-step) (alist-ref 'cell-accuracy last-step)))))
  (let ((result (trm-evaluate model test vars: (trainer-eval-vars trainer))))
    (printf "~%Held-out 4x4 puzzles (EMA weights): cell accuracy ~A, exact ~A~%"
            (alist-ref 'cell-accuracy result) (alist-ref 'exact-accuracy result))
    (printf "Halting steps: ~S~%" (alist-ref 'halt-steps result))))

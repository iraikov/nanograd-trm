;;;; test-sudoku.scm
;;;;
;;;; Tests for Sudoku data (nanograd-trm-sudoku): shapes, grids and their
;;;; text form, the solver on known puzzles (with 0, 1 and many
;;;; solutions), puzzle generation (uniqueness, bands, reproducibility),
;;;; validity-preserving transformations, the token encoding, training
;;;; examples, CBOR dataset files and the CSV reader.

(import scheme
        (chicken base)
        (chicken condition)
        (chicken file)
        (chicken format)
        (chicken io)
        (srfi 1)
        test
        nanograd-spec
        nanograd-trm-train
        nanograd-trm-sudoku)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

(define (grid shape str) (string->sudoku-grid shape str))

(define (solution-of g)
  (let-values (((s nodes) (sudoku-solve g))) s))

(define (nodes-of g #!key (rules 'naked))
  (let-values (((s nodes) (sudoku-solve g rules: rules))) nodes))

(define (count-of g #!key (limit 2))
  (let-values (((n nodes) (sudoku-count-solutions g limit: limit))) n))

(define (puzzle-tokens p)
  (list (sudoku-grid->tokens (sudoku-puzzle-grid p))
        (sudoku-grid->tokens (sudoku-puzzle-solution p))
        (sudoku-puzzle-nodes p)))

;; A 4x4 grid and a unique puzzle taken from it.
(define solution-4x4-string "1234 3412 2143 4321")
(define puzzle-4x4-string   "1... .4.. ..4. .3.1")

;; A well-known 9x9 puzzle and its solution.
(define puzzle-9x9-string
  "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79")
(define solution-9x9-string
  "534678912672195348198342567859761423426853791713924856961537284287419635345286179")

;; Checks that a puzzle is well formed: complete valid solution, givens
;; that agree with it, exactly one solution, and the solver finding the
;; stored solution with the stored node count.
(define (check-puzzle name p)
  (let ((g (sudoku-puzzle-grid p))
        (s (sudoku-puzzle-solution p)))
    (test-assert (string-append name ": solution is a complete grid")
                 (sudoku-grid-complete? s))
    (test-assert (string-append name ": givens agree with the solution")
                 (sudoku-grid-agrees? g s))
    (test (string-append name ": exactly one solution") 1 (count-of g))
    (test-assert (string-append name ": solver finds the stored solution")
                 (sudoku-grid=? s (solution-of g)))
    (test (string-append name ": stored node count") (nodes-of g) (sudoku-puzzle-nodes p))))

;;; ==================================================================
;;; Shapes and grids
;;; ==================================================================

(test-group "Shapes"
  (test "4x4 size" 4 (sudoku-shape-size shape-4x4))
  (test "6x6 size" 6 (sudoku-shape-size shape-6x6))
  (test "6x6 boxes are 2 rows by 3 columns" '(2 3)
        (list (sudoku-shape-box-height shape-6x6) (sudoku-shape-box-width shape-6x6)))
  (test "9x9 sequence length" 81 (sudoku-shape-cells shape-9x9))
  (test "6x6 vocabulary size" 7 (sudoku-vocab-size shape-6x6))
  (test-assert "equal shapes" (sudoku-shape=? shape-6x6 (make-sudoku-shape 2 3)))
  (test-assert "2x3 and 3x2 boxes differ" (not (sudoku-shape=? shape-6x6 (make-sudoku-shape 3 2))))
  (test-assert "box dimensions must be positive" (raises? (lambda () (make-sudoku-shape 0 2)))))

(test-group "Grids"
  (let ((s (grid shape-4x4 solution-4x4-string))
        (p (grid shape-4x4 puzzle-4x4-string)))
    (test "entries in row-major order" '(1 2 3 4 3 4 1 2 2 1 4 3 4 3 2 1)
          (sudoku-grid->list s))
    (test "entry at row 2, column 1" 1 (sudoku-grid-ref s 2 1))
    (test "givens of the puzzle" 5 (sudoku-grid-givens p))
    (test-assert "solution is complete" (sudoku-grid-complete? s))
    (test-assert "puzzle is valid but not complete"
                 (and (sudoku-grid-valid? p) (not (sudoku-grid-complete? p))))
    (test-assert "puzzle agrees with the solution" (sudoku-grid-agrees? p s))
    (test-assert "a different digit disagrees"
                 (not (sudoku-grid-agrees? (grid shape-4x4 "2... .... .... ....") s)))
    (test-assert "repeated digit in a row is invalid"
                 (not (sudoku-grid-valid? (grid shape-4x4 "1..1 .... .... ...."))))
    (test-assert "repeated digit in a column is invalid"
                 (not (sudoku-grid-valid? (grid shape-4x4 "1... .... 1... ...."))))
    (test-assert "repeated digit in a box is invalid"
                 (not (sudoku-grid-valid? (grid shape-4x4 "1... .1.. .... ...."))))
    (test-assert "6x6 box spans three columns"
                 (not (sudoku-grid-valid? (grid shape-6x6 "1..... ..1... ...... ...... ...... ......"))))
    (test-assert "6x6 cells in different boxes"
                 (sudoku-grid-valid? (grid shape-6x6 "1..... ...1.. ...... ...... ...... ......")))
    (test "text form" "12|34\n34|12\n--+--\n21|43\n43|21" (sudoku-grid->string s))
    (test-assert "text form reads back"
                 (sudoku-grid=? p (grid shape-4x4 (sudoku-grid->string p))))
    (test "6x6 text form has a band line"
          "1.3|...\n...|...\n---+---\n...|...\n...|...\n---+---\n...|...\n...|..6"
          (sudoku-grid->string
           (grid shape-6x6 "1.3... ...... ...... ...... ...... .....6")))
    (test-assert "wrong number of entries"
                 (raises? (lambda () (make-sudoku-grid shape-4x4 (iota 15)))))
    (test-assert "entry out of range"
                 (raises? (lambda () (make-sudoku-grid shape-4x4 (make-list 16 5)))))))

;;; ==================================================================
;;; Solver
;;; ==================================================================

(test-group "Solver: known puzzles"
  (let ((p (grid shape-4x4 puzzle-4x4-string)))
    (test-assert "4x4 puzzle solved"
                 (sudoku-grid=? (grid shape-4x4 solution-4x4-string) (solution-of p)))
    (test "4x4 puzzle has one solution" 1 (count-of p))
    (test-assert "4x4 puzzle is unique" (sudoku-unique? p)))
  (let ((p (grid shape-9x9 puzzle-9x9-string))
        (s (grid shape-9x9 solution-9x9-string)))
    (test-assert "9x9 puzzle solved" (sudoku-grid=? s (solution-of p)))
    (test-assert "9x9 puzzle solved with hidden singles"
                 (sudoku-grid=? s (let-values (((g n) (sudoku-solve p rules: 'hidden))) g)))
    (test "9x9 puzzle has one solution" 1 (count-of p))
    (test "a full grid takes one node" 1 (nodes-of s))
    (test-assert "node count is positive" (>= (nodes-of p) 1)))
  (test-assert "unknown propagation rules"
               (raises? (lambda () (sudoku-solve (make-empty-sudoku-grid shape-4x4)
                                                 rules: 'none)))))

(test-group "Solver: counting solutions"
  (let ((empty (make-empty-sudoku-grid shape-4x4)))
    (test "empty 4x4 grid has 288 solutions" 288 (count-of empty limit: 1000))
    (test "counting stops at the limit" 5 (count-of empty limit: 5))
    (test-assert "empty grid is not unique" (not (sudoku-unique? empty))))
  (let ((conflict (grid shape-4x4 "11.. .... .... ....")))
    (test "conflicting givens: no solution" 0 (count-of conflict))
    (test-assert "conflicting givens: solve gives #f" (not (solution-of conflict))))
  ;; Row 0 needs 3 and 4 in column 2, which already holds both.
  (let ((dead-end (grid shape-4x4 "12.. .... ..3. ..4.")))
    (test-assert "givens without a conflict" (sudoku-grid-valid? dead-end))
    (test "unsolvable puzzle: no solution" 0 (count-of dead-end))
    (test-assert "unsolvable puzzle: solve gives #f" (not (solution-of dead-end))))
  ;; The blanked cells form a rectangle of 1s and 2s across two boxes,
  ;; which can be filled either way.
  (test "two solutions" 2
        (count-of (grid shape-4x4 "..34 3412 ..43 4321") limit: 10))
  (test-assert "the limit must be positive"
               (raises? (lambda () (sudoku-count-solutions
                                    (make-empty-sudoku-grid shape-4x4) limit: 0)))))

;;; ==================================================================
;;; Generation
;;; ==================================================================

;; Node counts with naked singles: (puzzle, nodes to the first solution,
;; nodes to count up to two solutions), as found by a direct
;; backtracking solver over digit masks that branches on the first cell
;; with the fewest candidates.
(define reference-node-counts
  '(("000500003000040002010000060020100004" 3 3)
    ("000200030001005000642000000106400300" 3 5)
    ("000000300460000000006512010204002000" 6 7)
    ("010000000020600001000300004200003005" 4 11)
    ("805000003000307200000000070000068005400070009007050000006049500004000100300002000"
     247 381)))

(test-group "Solver: node counts"
  (for-each
   (lambda (r)
     (let* ((str (car r))
            (shape (if (= (string-length str) 81) shape-9x9 shape-6x6))
            (g (grid shape str)))
       (test (sprintf "~Ax~A puzzle ~A...: nodes to solve" (sudoku-shape-size shape)
                      (sudoku-shape-size shape) (substring str 0 12))
             (cadr r) (nodes-of g))
       (test (sprintf "~Ax~A puzzle ~A...: nodes to count" (sudoku-shape-size shape)
                      (sudoku-shape-size shape) (substring str 0 12))
             (caddr r)
             (let-values (((n nodes) (sudoku-count-solutions g limit: 2))) nodes))))
   reference-node-counts)
  (let ((g (grid shape-9x9 (car (last reference-node-counts)))))
    (test "hidden singles need fewer nodes" 9 (nodes-of g rules: 'hidden))
    (let ((stats (sudoku-solve-stats g)))
      (test "search counts: keys" '(nodes states guesses updates) (map car stats))
      (test "search counts: nodes as from sudoku-solve" 247 (alist-ref 'nodes stats))
      (test "search counts: nodes are 1 + guesses" (+ 1 (alist-ref 'guesses stats))
            (alist-ref 'nodes stats))
      (test-assert "search counts: forced moves are states too"
                   (> (alist-ref 'states stats) (alist-ref 'nodes stats))))
    (test "search counts of a full grid" 1
          (alist-ref 'nodes (sudoku-solve-stats (grid shape-9x9 solution-9x9-string))))
    (test "search counts with conflicting givens" '(0 0 0 0)
          (map cdr (sudoku-solve-stats (grid shape-4x4 "11.. .... .... ...."))))
    ;; Two puzzles that both take one node differ in their updates.
    (test-assert "updates separate puzzles of one node"
                 (let ((u (lambda (str)
                            (alist-ref 'updates (sudoku-solve-stats (grid shape-4x4 str))))))
                   (not (= (u puzzle-4x4-string) (u "1234 34.. .... ....")))))))

(test-group "Random full grids"
  (let ((rng (make-rng 11)))
    (for-each (lambda (shape)
                (let ((g (sudoku-random-grid shape rng)))
                  (test-assert (sprintf "random ~Ax~A grid is complete"
                                        (sudoku-shape-size shape) (sudoku-shape-size shape))
                               (sudoku-grid-complete? g))))
              (list shape-4x4 shape-6x6 shape-9x9)))
  (test-assert "different draws give different 6x6 grids"
               (let ((rng (make-rng 11)))
                 (not (sudoku-grid=? (sudoku-random-grid shape-6x6 rng)
                                     (sudoku-random-grid shape-6x6 rng))))))

(test-group "Generated 4x4 puzzles"
  (let ((d (generate-sudoku-dataset shape-4x4 8 seed: 1)))
    (test "dataset size" 8 (sudoku-dataset-size d))
    (test-assert "puzzles are distinct"
                 (= 8 (length (delete-duplicates (map puzzle-tokens (sudoku-dataset-puzzles d))))))
    (for-each (lambda (p i) (check-puzzle (sprintf "4x4 puzzle ~A" i) p))
              (sudoku-dataset-puzzles d) (iota 8))))

(test-group "Generated 6x6 puzzles"
  (let ((d (generate-sudoku-dataset shape-6x6 6 seed: 2)))
    (for-each (lambda (p i) (check-puzzle (sprintf "6x6 puzzle ~A" i) p))
              (sudoku-dataset-puzzles d) (iota 6))))

(test-group "Difficulty bands"
  (let ((d (generate-sudoku-dataset shape-4x4 4 seed: 3 min-givens: 8)))
    (test "removal stops at min-givens" '(8 8 8 8)
          (map sudoku-puzzle-givens (sudoku-dataset-puzzles d))))
  (let ((d (generate-sudoku-dataset shape-6x6 4 seed: 4 max-givens: 11)))
    (test-assert "givens at most max-givens"
                 (every (lambda (p) (<= (sudoku-puzzle-givens p) 11))
                        (sudoku-dataset-puzzles d))))
  (let ((d (generate-sudoku-dataset shape-6x6 3 seed: 5 min-nodes: 2)))
    (test-assert "node counts at least min-nodes"
                 (every (lambda (p) (>= (sudoku-puzzle-nodes p) 2))
                        (sudoku-dataset-puzzles d)))
    (for-each (lambda (p i) (check-puzzle (sprintf "6x6 band puzzle ~A" i) p))
              (sudoku-dataset-puzzles d) (iota 3)))
  (let ((d (generate-sudoku-dataset shape-6x6 3 seed: 5 max-nodes: 1)))
    (test "node counts at most max-nodes" '(1 1 1)
          (map sudoku-puzzle-nodes (sudoku-dataset-puzzles d))))
  (test-assert "an empty band is an error"
               (raises? (lambda () (sudoku-generate-puzzle shape-4x4 (make-rng 0)
                                                           min-nodes: 2 max-tries: 5)))))

(test-group "Stratified datasets"
  (let* ((d (generate-stratified-sudoku-dataset shape-6x6 7 '(1 2 3) seed: 6))
         (nodes (map sudoku-puzzle-nodes (sudoku-dataset-puzzles d))))
    (test "dataset size" 7 (sudoku-dataset-size d))
    (test "first bands take the remainder; blocks in band order" '(1 1 1 2 2)
          (take nodes 5))
    (test-assert "the last band has no upper bound"
                 (every (lambda (n) (>= n 3)) (drop nodes 5)))
    (test "settings record the bands" '(1 2 3)
          (alist-ref 'node-bands (sudoku-dataset-settings d)))
    (for-each (lambda (p i) (check-puzzle (sprintf "stratified puzzle ~A" i) p))
              (sudoku-dataset-puzzles d) (iota 7))
    (test "same seed, same dataset"
          (map puzzle-tokens (sudoku-dataset-puzzles d))
          (map puzzle-tokens (sudoku-dataset-puzzles
                              (generate-stratified-sudoku-dataset shape-6x6 7 '(1 2 3)
                                                                  seed: 6)))))
  (let* ((plain (generate-sudoku-dataset shape-4x4 4 seed: 7))
         (keys (map puzzle-tokens (sudoku-dataset-puzzles plain)))
         (one-band (lambda (exclude)
                     (map puzzle-tokens
                          (sudoku-dataset-puzzles
                           (generate-stratified-sudoku-dataset shape-4x4 4 '(1) seed: 7
                                                               exclude: exclude))))))
    (test "a single band from 1 is plain generation" keys (one-band #f))
    (test-assert "excluded puzzles are drawn again"
                 (let ((drawn (one-band (lambda (p) (member (puzzle-tokens p) keys)))))
                   (and (= 4 (length drawn))
                        (not (any (lambda (k) (member k keys)) drawn))))))
  (test-assert "excluding every puzzle is an error"
               (raises? (lambda () (generate-sudoku-dataset shape-4x4 2 seed: 1 max-tries: 10
                                                            exclude: (lambda (p) #t)))))
  (for-each (lambda (bands)
              (test-assert (sprintf "bands ~S are rejected" bands)
                           (raises? (lambda ()
                                      (generate-stratified-sudoku-dataset shape-4x4 2 bands)))))
            '(() (2 1) (0 1) (1 1))))

(test-group "Reproducibility"
  (let ((tokens (lambda (d) (map puzzle-tokens (sudoku-dataset-puzzles d)))))
    (test "same seed, same 4x4 dataset"
          (tokens (generate-sudoku-dataset shape-4x4 5 seed: 42))
          (tokens (generate-sudoku-dataset shape-4x4 5 seed: 42)))
    (test "same seed, same 6x6 dataset"
          (tokens (generate-sudoku-dataset shape-6x6 3 seed: 42))
          (tokens (generate-sudoku-dataset shape-6x6 3 seed: 42)))
    (test-assert "different seeds, different datasets"
                 (not (equal? (tokens (generate-sudoku-dataset shape-6x6 3 seed: 42))
                              (tokens (generate-sudoku-dataset shape-6x6 3 seed: 43)))))
    (let ((d (generate-sudoku-dataset shape-6x6 2 seed: 9 min-givens: 12)))
      (test "settings record the seed" 9 (alist-ref 'seed (sudoku-dataset-settings d)))
      (test "settings record the box shape" '(2 3)
            (list (alist-ref 'box-height (sudoku-dataset-settings d))
                  (alist-ref 'box-width (sudoku-dataset-settings d))))
      (test "settings record min-givens" 12
            (alist-ref 'min-givens (sudoku-dataset-settings d))))))

;;; ==================================================================
;;; Augmentation
;;; ==================================================================

;; Checks that the transform keeps a puzzle well formed and maps the
;; givens onto the transformed solution cell for cell: a cell is given
;; in the result exactly when its source cell was given.
(define (check-transform name tf p)
  (let* ((q (sudoku-transform-puzzle tf p))
         (g (sudoku-puzzle-grid q))
         (s (sudoku-puzzle-solution q)))
    (test-assert (string-append name ": solution stays complete") (sudoku-grid-complete? s))
    (test-assert (string-append name ": givens stay valid") (sudoku-grid-valid? g))
    (test-assert (string-append name ": givens agree with the solution")
                 (sudoku-grid-agrees? g s))
    (test (string-append name ": same number of givens")
          (sudoku-puzzle-givens p) (sudoku-puzzle-givens q))
    (test-assert (string-append name ": solution is the transformed solution")
                 (sudoku-grid=? s (sudoku-transform-grid tf (sudoku-puzzle-solution p))))
    (test (string-append name ": still exactly one solution") 1 (count-of g))
    (test-assert (string-append name ": solver finds the transformed solution")
                 (sudoku-grid=? s (solution-of g)))
    (test (string-append name ": node count measured again") (nodes-of g) (sudoku-puzzle-nodes q))
    q))

(test-group "Transformations by hand"
  (let ((s (grid shape-4x4 solution-4x4-string)))
    (test-assert "identity"
                 (sudoku-grid=? s (sudoku-transform-grid (sudoku-identity-transform shape-4x4) s)))
    (test "digit relabelling" '(2 1 4 3 4 3 2 1 1 2 3 4 3 4 1 2)
          (sudoku-grid->list
           (sudoku-transform-grid (make-sudoku-transform shape-4x4 digits: '(2 1 4 3)) s)))
    (test "rows swapped within a band" '(3 4 1 2 1 2 3 4 2 1 4 3 4 3 2 1)
          (sudoku-grid->list
           (sudoku-transform-grid (make-sudoku-transform shape-4x4 rows: '(1 0 2 3)) s)))
    (test "bands swapped" '(2 1 4 3 4 3 2 1 1 2 3 4 3 4 1 2)
          (sudoku-grid->list
           (sudoku-transform-grid (make-sudoku-transform shape-4x4 rows: '(2 3 0 1)) s)))
    (test "stacks swapped" '(3 4 1 2 1 2 3 4 4 3 2 1 2 1 4 3)
          (sudoku-grid->list
           (sudoku-transform-grid (make-sudoku-transform shape-4x4 cols: '(2 3 0 1)) s)))
    (test "transposed" '(1 3 2 4 2 4 1 3 3 1 4 2 4 2 3 1)
          (sudoku-grid->list
           (sudoku-transform-grid (make-sudoku-transform shape-4x4 transpose?: #t) s)))
    (test "reordering comes before transposition" '(3 1 2 4 4 2 1 3 1 3 4 2 2 4 3 1)
          (sudoku-grid->list
           (sudoku-transform-grid
            (make-sudoku-transform shape-4x4 rows: '(1 0 2 3) transpose?: #t) s))))
  (test-assert "row order that breaks a band"
               (raises? (lambda () (make-sudoku-transform shape-4x4 rows: '(0 2 1 3)))))
  (test-assert "6x6 column order must keep stacks of three"
               (raises? (lambda () (make-sudoku-transform shape-6x6 cols: '(0 1 3 2 4 5)))))
  (test-assert "6x6 column order within stacks"
               (sudoku-transform? (make-sudoku-transform shape-6x6 cols: '(3 5 4 2 0 1))))
  (test-assert "not a digit permutation"
               (raises? (lambda () (make-sudoku-transform shape-4x4 digits: '(1 1 2 3)))))
  (test-assert "no transposition of 2x3 boxes"
               (raises? (lambda () (make-sudoku-transform shape-6x6 transpose?: #t)))))

(test-group "Random transformations keep puzzles valid"
  (let* ((rng (make-rng 21))
         (p4 (car (sudoku-dataset-puzzles (generate-sudoku-dataset shape-4x4 1 seed: 6))))
         (p6 (car (sudoku-dataset-puzzles (generate-sudoku-dataset shape-6x6 1 seed: 6))))
         (only (lambda (shape kind)
                 (random-sudoku-transform shape rng
                                          digits?: (eq? kind 'digits) rows?: (eq? kind 'rows)
                                          bands?: (eq? kind 'bands) cols?: (eq? kind 'cols)
                                          stacks?: (eq? kind 'stacks)
                                          transpose?: (eq? kind 'transpose)))))
    (for-each
     (lambda (kind)
       (check-transform (sprintf "6x6 ~A" kind) (only shape-6x6 kind) p6)
       (check-transform (sprintf "4x4 ~A" kind) (only shape-4x4 kind) p4))
     '(digits rows bands cols stacks transpose))
    (let ((changed
           (filter (lambda (i)
                     (let ((tf (random-sudoku-transform shape-6x6 rng)))
                       (check-transform (sprintf "6x6 all kinds ~A" i) tf p6)
                       (not (sudoku-grid=? (sudoku-puzzle-grid p6)
                                           (sudoku-transform-grid tf (sudoku-puzzle-grid p6))))))
                   (iota 4))))
      (test-assert "random transformations change the puzzle" (pair? changed)))
    (test-assert "transposition draws are ignored for 2x3 boxes"
                 (every (lambda (i) (sudoku-transform? (only shape-6x6 'transpose))) (iota 5)))))

(test-group "9x9 light check"
  (let* ((p (make-sudoku-puzzle (grid shape-9x9 puzzle-9x9-string)
                                (grid shape-9x9 solution-9x9-string)
                                nodes: (nodes-of (grid shape-9x9 puzzle-9x9-string))))
         (tf (random-sudoku-transform shape-9x9 (make-rng 5))))
    (check-transform "9x9 all kinds" tf p)))

;;; ==================================================================
;;; Encoding and training examples
;;; ==================================================================

(test-group "Token encoding"
  (let* ((p (car (sudoku-dataset-puzzles (generate-sudoku-dataset shape-6x6 1 seed: 8))))
         (tokens (sudoku-grid->tokens (sudoku-puzzle-grid p))))
    (test "sequence length" 36 (length tokens))
    (test-assert "tokens in 0 .. k" (every (lambda (t) (<= 0 t 6)) tokens))
    (test "blanks are token 0" (- 36 (sudoku-puzzle-givens p)) (count zero? tokens))
    (test-assert "round trip" (sudoku-grid=? (sudoku-puzzle-grid p)
                                             (tokens->sudoku-grid shape-6x6 tokens)))
    (test "first row of a known grid" '(1 2 3 4)
          (take (sudoku-grid->tokens (grid shape-4x4 solution-4x4-string)) 4))))

(test-group "Training examples"
  (let* ((d (generate-sudoku-dataset shape-6x6 2 seed: 10))
         (p (car (sudoku-dataset-puzzles d)))
         (e (sudoku-puzzle->trm-example p))
         (tokens (sudoku-grid->tokens (sudoku-puzzle-grid p))))
    (test-assert "is a trm-example" (trm-example? e))
    (test "input tokens are the givens" tokens (trm-example-tokens e))
    (test "targets are the solution"
          (sudoku-grid->tokens (sudoku-puzzle-solution p)) (trm-example-targets e))
    (test "mask length" 36 (length (trm-example-mask e)))
    (test "mask: 0 on givens, 1 on blanks"
          (map (lambda (t) (if (zero? t) 1 0)) tokens) (trm-example-mask e))
    (test "mask counts the blanks" (- 36 (sudoku-puzzle-givens p))
          (apply + (trm-example-mask e)))
    (test "one example per puzzle" 2 (length (sudoku-dataset->trm-examples d)))))

;;; ==================================================================
;;; Files
;;; ==================================================================

(test-group "CBOR dataset files"
  (let ((d (generate-sudoku-dataset shape-6x6 4 seed: 12 max-givens: 12))
        (file (create-temporary-file "cbor")))
    (write-sudoku-dataset file d)
    (let ((r (read-sudoku-dataset file)))
      (test-assert "shape" (sudoku-shape=? shape-6x6 (sudoku-dataset-shape r)))
      (test "size" 4 (sudoku-dataset-size r))
      (test "puzzles, solutions and node counts"
            (map puzzle-tokens (sudoku-dataset-puzzles d))
            (map puzzle-tokens (sudoku-dataset-puzzles r)))
      (test "givens" (map sudoku-puzzle-givens (sudoku-dataset-puzzles d))
            (map sudoku-puzzle-givens (sudoku-dataset-puzzles r)))
      (test "settings" (sudoku-dataset-settings d) (sudoku-dataset-settings r)))
    (let ((d2 (make-sudoku-dataset shape-4x4
                                   (list (make-sudoku-puzzle
                                          (grid shape-4x4 puzzle-4x4-string)
                                          (grid shape-4x4 solution-4x4-string))))))
      (write-sudoku-dataset file d2)
      (test "unmeasured node count stays unset" '(#f)
            (map sudoku-puzzle-nodes (sudoku-dataset-puzzles (read-sudoku-dataset file)))))
    (with-output-to-file file (lambda () (display "not cbor")))
    (test-assert "a file of another kind is refused"
                 (raises? (lambda () (read-sudoku-dataset file))))
    (delete-file* file)))

(test-group "CSV reader"
  (let ((file (create-temporary-file "csv")))
    (with-output-to-file file
      (lambda ()
        (printf "source,question,answer,rating~%")
        (printf "a,~A,~A,3~%" puzzle-9x9-string solution-9x9-string)
        (printf "~%")
        (printf "b,~A,~A,0~%" solution-9x9-string solution-9x9-string)
        (printf "\"c, quoted\",\"~A\",~A,1~%" puzzle-9x9-string solution-9x9-string)))
    (let* ((d (read-sudoku-csv file shape-9x9))
           (p (car (sudoku-dataset-puzzles d))))
      (test "all rows read, blank lines skipped" 3 (sudoku-dataset-size d))
      (test-assert "quoted fields, with a comma inside one"
                   (sudoku-grid=? (grid shape-9x9 puzzle-9x9-string)
                                  (sudoku-puzzle-grid (third (sudoku-dataset-puzzles d)))))
      (test-assert "givens" (sudoku-grid=? (grid shape-9x9 puzzle-9x9-string)
                                           (sudoku-puzzle-grid p)))
      (test-assert "solution" (sudoku-grid=? (grid shape-9x9 solution-9x9-string)
                                             (sudoku-puzzle-solution p)))
      (test "node count unset by default" #f (sudoku-puzzle-nodes p)))
    (let ((d (read-sudoku-csv file shape-9x9 limit: 1 measure?: #t)))
      (test "limit" 1 (sudoku-dataset-size d))
      (test "measured node count" (nodes-of (grid shape-9x9 puzzle-9x9-string))
            (sudoku-puzzle-nodes (car (sudoku-dataset-puzzles d)))))
    (with-output-to-file file
      (lambda () (printf "source,rating~%a,3~%")))
    (test-assert "missing question column"
                 (raises? (lambda () (read-sudoku-csv file shape-9x9))))
    (delete-file* file)))

;;; ==================================================================
;;; Symmetry classes
;;; ==================================================================

(define (relabelled tokens)
  ;; TOKENS with the digits renamed in order of first appearance.
  (let loop ((ts tokens) (m '()) (next 1) (out '()))
    (cond ((null? ts) (reverse out))
          ((zero? (car ts)) (loop (cdr ts) m next (cons 0 out)))
          ((assv (car ts) m) => (lambda (e) (loop (cdr ts) m next (cons (cdr e) out))))
          (else (loop (cdr ts) (cons (cons (car ts) next) m) (+ next 1) (cons next out))))))

(define (lex<? a b)
  (and (pair? a)
       (or (< (car a) (car b))
           (and (= (car a) (car b)) (lex<? (cdr a) (cdr b))))))

(define (orders-keeping groups size)
  ;; All orders of GROUPS * SIZE lines keeping groups together, built
  ;; independently of the module: (group order) x (order within each).
  (let ((perms (lambda (xs)
                 (let p ((xs xs))
                   (if (null? xs) '(())
                       (append-map (lambda (x) (map (lambda (r) (cons x r)) (p (delete x xs))))
                                   xs))))))
    (append-map (lambda (go)
                  (let loop ((gs go))
                    (if (null? gs) '(())
                        (append-map (lambda (rest)
                                      (map (lambda (w) (append (map (lambda (j) (+ (* (car gs) size) j)) w)
                                                               rest))
                                           (perms (iota size))))
                                    (loop (cdr gs))))))
                (perms (iota groups)))))

(define (brute-canonical grid)
  ;; The lexicographic minimum of the relabelled grid over every
  ;; transformation, by enumeration with make-sudoku-transform.
  (let* ((shape (sudoku-grid-shape grid))
         (k (sudoku-shape-size shape))
         (h (sudoku-shape-box-height shape))
         (w (sudoku-shape-box-width shape)))
    (fold (lambda (form best) (if (or (not best) (lex<? form best)) form best))
          #f
          (append-map
           (lambda (rows)
             (append-map
              (lambda (cols)
                (map (lambda (t?)
                       (relabelled
                        (sudoku-grid->list
                         (sudoku-transform-grid
                          (make-sudoku-transform shape rows: rows cols: cols transpose?: t?)
                          grid))))
                     (if (= h w) '(#f #t) '(#f))))
              (orders-keeping (quotient k w) w)))
           (orders-keeping (quotient k h) h)))))

(test-group "Symmetry classes"
  (let ((puzzles (sudoku-dataset-puzzles (generate-sudoku-dataset shape-4x4 30 seed: 12))))
    (test "4x4: the canonical grid is the minimum over all transformations"
          (map (lambda (p) (brute-canonical (sudoku-puzzle-grid p))) puzzles)
          (map (lambda (p) (sudoku-grid->list (sudoku-canonical-grid (sudoku-puzzle-grid p))))
               puzzles)))
  (let ((puzzles (sudoku-dataset-puzzles (generate-sudoku-dataset shape-6x6 3 seed: 12))))
    (test "6x6: the canonical grid is the minimum over all transformations"
          (map (lambda (p) (brute-canonical (sudoku-puzzle-grid p))) puzzles)
          (map (lambda (p) (sudoku-grid->list (sudoku-canonical-grid (sudoku-puzzle-grid p))))
               puzzles)))
  (for-each
   (lambda (shape name)
     (let* ((rng (make-rng 21))
            (puzzles (sudoku-dataset-puzzles (generate-sudoku-dataset shape 3 seed: 13)))
            (grids (map sudoku-puzzle-grid puzzles))
            (canonical (map sudoku-canonical-grid grids)))
       (test-assert (sprintf "~A: unchanged by random transformations" name)
                    (every (lambda (g c)
                             (every (lambda (i)
                                      (sudoku-grid=? c (sudoku-canonical-grid
                                                        (sudoku-transform-grid
                                                         (random-sudoku-transform shape rng) g))))
                                    (iota 3)))
                           grids canonical))
       (test-assert (sprintf "~A: canonical grids are their own canonical grids" name)
                    (every (lambda (c) (sudoku-grid=? c (sudoku-canonical-grid c))) canonical))
       (test-assert (sprintf "~A: a member of the class" name)
                    (every sudoku-equivalent? grids canonical))
       (test (sprintf "~A: digits in order of first appearance" name)
             (iota (sudoku-shape-size shape) 1)
             (delete-duplicates (remove zero? (sudoku-grid->list (car canonical)))))))
   (list shape-4x4 shape-6x6 shape-9x9) '("4x4" "6x6" "9x9"))
  (test "puzzles with different numbers of givens are not equivalent" #f
        (sudoku-equivalent? (string->sudoku-grid shape-4x4 "1... .4.. ..4. .3.1")
                            (string->sudoku-grid shape-4x4 "12.. .4.. ..4. .3.1")))
  (test "grids of different shapes are not equivalent" #f
        (sudoku-equivalent? (make-empty-sudoku-grid shape-4x4) (make-empty-sudoku-grid shape-6x6))))

(test-exit)

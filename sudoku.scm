;;;; sudoku.scm - Sudoku puzzles for the Tiny Recursive Model
;;;
;;; A Sudoku of size k has a k x k grid divided into boxes of h rows
;;; and w columns, with k = h w.  Every row, column and box must hold
;;; each of the digits 1 .. k exactly once.  This module covers any box
;;; shape; the ones used here are 4x4 (2x2 boxes), 6x6 Shidoku (2x3
;;; boxes) and 9x9 (3x3 boxes).
;;;
;;; The module provides:
;;;
;;;   - grids and puzzles as datatype records;
;;;   - an exact solver (exact cover with constraint propagation),
;;;     which returns the first solution, the number of search nodes it
;;;     visited (a measure of difficulty) and, up to a limit, the number
;;;     of solutions (for checking that a puzzle is unique);
;;;   - a generator: a random full grid, from which cells are removed
;;;     as long as the solution stays unique, aiming at a band of
;;;     givens and of search nodes;
;;;   - validity-preserving transformations for data augmentation:
;;;     digit relabelling, row permutations within bands, band
;;;     permutations, the same for columns and stacks, and transposition
;;;     (square boxes only);
;;;   - the token encoding read by the model (0 = blank, 1 .. k the
;;;     digits, row-major, sequence length k^2, vocabulary size k + 1)
;;;     and conversion to training examples;
;;;   - datasets: reproducible generation from a seed, optionally in
;;;     equal shares from bands of solver node counts, and files in
;;;     CBOR holding puzzles, solutions, difficulty and the settings
;;;     used to generate them;
;;;   - a reader for Sudoku files in CSV form, such as Sudoku-Extreme
;;;     (parsed with the tabular egg).
;;;
;;; All random choices are drawn from a generator passed in by the
;;; caller (make-rng from nanograd-spec), so a dataset is fully
;;; determined by its seed and settings.
;;;
;;; The solver states Sudoku as an exact cover problem and searches it
;;; with the exact-cover egg (a purely functional Algorithm X): every
;;; cell, and every digit in every row, column and box, must be covered
;;; by exactly one placement of a digit in a cell.  The givens are
;;; placed first.  The search then repeatedly picks the constraint with
;;; the fewest placements left; one with a single placement is a forced
;;; move, and one with none ends the branch.  Two propagation rule sets
;;; are offered: 'naked considers only the cell constraints (a forced
;;; move is a cell with one candidate, a naked single), 'hidden all of
;;; them (adding a digit with one place in a unit, a hidden single).
;;; With 'naked the search branches on the blank cell with the fewest
;;; candidates (the first such cell in row-major order), trying its
;;; digits in increasing order.  The node count of a search is 1 plus the
;;; number of states reached by a guess, a choice among two or more
;;; placements, so a puzzle solved by forced moves alone takes one node.

(module nanograd-trm-sudoku
  (
   ;; Shapes
   sudoku-shape sudoku-shape? make-sudoku-shape sudoku-shape=?
   sudoku-shape-box-height sudoku-shape-box-width
   sudoku-shape-size sudoku-shape-cells sudoku-vocab-size
   shape-4x4 shape-6x6 shape-9x9

   ;; Grids
   sudoku-grid sudoku-grid? make-sudoku-grid make-empty-sudoku-grid
   sudoku-grid-shape sudoku-grid-ref sudoku-grid->list sudoku-grid->vector
   sudoku-grid=? sudoku-grid-givens
   sudoku-grid-valid? sudoku-grid-complete? sudoku-grid-agrees?
   sudoku-grid->string string->sudoku-grid

   ;; Solver
   sudoku-solve sudoku-solve-stats sudoku-count-solutions sudoku-unique?

   ;; Puzzles and generation
   sudoku-puzzle sudoku-puzzle? make-sudoku-puzzle
   sudoku-puzzle-grid sudoku-puzzle-solution sudoku-puzzle-nodes
   sudoku-puzzle-givens sudoku-puzzle-shape
   sudoku-random-grid sudoku-generate-puzzle

   ;; Augmentation
   sudoku-transform sudoku-transform? make-sudoku-transform
   sudoku-identity-transform random-sudoku-transform
   sudoku-transform-grid sudoku-transform-puzzle
   sudoku-canonical-grid sudoku-equivalent?

   ;; Encoding
   sudoku-grid->tokens tokens->sudoku-grid sudoku-puzzle->trm-example

   ;; Datasets
   sudoku-dataset sudoku-dataset? make-sudoku-dataset
   sudoku-dataset-shape sudoku-dataset-puzzles sudoku-dataset-settings
   sudoku-dataset-size sudoku-dataset->trm-examples
   generate-sudoku-dataset generate-stratified-sudoku-dataset
   write-sudoku-dataset read-sudoku-dataset
   read-sudoku-csv
   )

  (import
   scheme
   (only (scheme base) vector-map vector-copy vector-for-each)
   (chicken base)
   (chicken fixnum)
   (chicken format)
   (chicken string)
   (srfi 1)
   (srfi 4)
   (srfi 69)
   datatype
   matchable
   (only cbor write-cbor-file read-cbor-file)
   (rename (only tabular reader*) (reader* csv-reader*))
   (only exact-cover make-exact-cover exact-cover-choose exact-cover-fold
         search-stats-nodes search-stats-guesses search-stats-updates)
   (only nanograd-spec make-rng rng-uniform)
   (only nanograd-trm-train make-trm-example)
   )

  ;;; ==================================================================
  ;;; Shapes
  ;;; ==================================================================

  (define (positive-fixnum? x) (and (fixnum? x) (fx> x 0)))

  ;; A shape holds the box dimensions and the tables the solver and the
  ;; transformations use: the row, column and box of every cell, and
  ;; the cells of every unit.  Units are numbered rows 0 .. k-1, columns
  ;; k .. 2k-1 and boxes 2k .. 3k-1; boxes are numbered row-major.  The
  ;; last field is a promise of the solver's initial search states, built
  ;; the first time the shape is solved.
  (define-datatype sudoku-shape sudoku-shape?
    (SudokuShape (box-height positive-fixnum?)
                 (box-width positive-fixnum?)
                 (cell-row vector?)
                 (cell-col vector?)
                 (cell-box vector?)
                 (units vector?)
                 (covers promise?)))

  (define (make-sudoku-shape box-height box-width)
    "The shape of Sudoku whose boxes have BOX-HEIGHT rows and BOX-WIDTH
     columns; the grid has k = BOX-HEIGHT * BOX-WIDTH rows and columns."
    (unless (and (positive-fixnum? box-height) (positive-fixnum? box-width))
      (error 'make-sudoku-shape "box dimensions must be positive integers"
             box-height box-width))
    (let* ((k (* box-height box-width))
           (L (* k k))
           (stacks (quotient k box-width))
           (cell-row (make-vector L))
           (cell-col (make-vector L))
           (cell-box (make-vector L))
           (members (make-vector (* 3 k) '())))
      (when (> k 30)
        (error 'make-sudoku-shape "grid too large for the digit masks and tokens" k))
      (do ((i (- L 1) (- i 1))) ((< i 0))
        (let* ((r (quotient i k))
               (c (remainder i k))
               (b (+ (* (quotient r box-height) stacks) (quotient c box-width))))
          (vector-set! cell-row i r)
          (vector-set! cell-col i c)
          (vector-set! cell-box i b)
          (for-each (lambda (u) (vector-set! members u (cons i (vector-ref members u))))
                    (list r (+ k c) (+ k k b)))))
      (letrec ((shape (SudokuShape box-height box-width cell-row cell-col cell-box
                                   (vector-map list->vector members)
                                   (delay (make-cover-states shape)))))
        shape)))

  (define (sudoku-shape-box-height s)
    (cases sudoku-shape s (SudokuShape (h w r c b u p) h)))
  (define (sudoku-shape-box-width s)
    (cases sudoku-shape s (SudokuShape (h w r c b u p) w)))
  (define (shape-cell-row s) (cases sudoku-shape s (SudokuShape (h w r c b u p) r)))
  (define (shape-cell-col s) (cases sudoku-shape s (SudokuShape (h w r c b u p) c)))
  (define (shape-cell-box s) (cases sudoku-shape s (SudokuShape (h w r c b u p) b)))
  (define (shape-units s) (cases sudoku-shape s (SudokuShape (h w r c b u p) u)))
  (define (shape-covers s) (cases sudoku-shape s (SudokuShape (h w r c b u p) p)))

  (define (sudoku-shape-size s)
    "The number k of rows, columns, boxes and digits."
    (* (sudoku-shape-box-height s) (sudoku-shape-box-width s)))

  (define (sudoku-shape-cells s)
    "The number of cells k^2, which is the sequence length of a puzzle."
    (let ((k (sudoku-shape-size s))) (* k k)))

  (define (sudoku-vocab-size s)
    "The number of token values: the blank and the k digits."
    (+ (sudoku-shape-size s) 1))

  (define (sudoku-shape=? a b)
    (and (= (sudoku-shape-box-height a) (sudoku-shape-box-height b))
         (= (sudoku-shape-box-width a) (sudoku-shape-box-width b))))

  (define shape-4x4 (make-sudoku-shape 2 2))
  (define shape-6x6 (make-sudoku-shape 2 3))
  (define shape-9x9 (make-sudoku-shape 3 3))

  ;;; ==================================================================
  ;;; Grids
  ;;; ==================================================================

  ;; A grid holds one entry per cell in row-major order: 0 for a blank,
  ;; 1 .. k for a digit.  The vector is never changed once the grid is
  ;; made.
  (define-datatype sudoku-grid sudoku-grid?
    (SudokuGrid (shape sudoku-shape?)
                (cells vector?)))

  (define (sudoku-grid-shape g) (cases sudoku-grid g (SudokuGrid (s v) s)))
  (define (grid-cells g) (cases sudoku-grid g (SudokuGrid (s v) v)))

  (define (make-sudoku-grid shape entries)
    "A grid of SHAPE with the given ENTRIES, a list or vector of k^2
     integers in row-major order, 0 for a blank and 1 .. k for a digit.
     The entries need not satisfy the Sudoku rules."
    (let* ((v (if (vector? entries) (vector-copy entries) (list->vector entries)))
           (k (sudoku-shape-size shape)))
      (unless (= (vector-length v) (sudoku-shape-cells shape))
        (error 'make-sudoku-grid "wrong number of entries"
               (vector-length v) (sudoku-shape-cells shape)))
      (vector-for-each
       (lambda (x)
         (unless (and (fixnum? x) (fx>= x 0) (fx<= x k))
           (error 'make-sudoku-grid "entry out of range" x)))
       v)
      (SudokuGrid shape v)))

  (define (make-empty-sudoku-grid shape)
    "The grid of SHAPE with every cell blank."
    (SudokuGrid shape (make-vector (sudoku-shape-cells shape) 0)))

  (define (sudoku-grid-ref g row col)
    "The entry at ROW and COL (from 0) of grid G; 0 for a blank."
    (vector-ref (grid-cells g)
                (+ (* row (sudoku-shape-size (sudoku-grid-shape g))) col)))

  (define (sudoku-grid->list g)
    "The entries of grid G in row-major order."
    (vector->list (grid-cells g)))

  (define (sudoku-grid->vector g)
    "A fresh vector of the entries of grid G in row-major order."
    (vector-copy (grid-cells g)))

  (define (sudoku-grid=? a b)
    (and (sudoku-shape=? (sudoku-grid-shape a) (sudoku-grid-shape b))
         (equal? (grid-cells a) (grid-cells b))))

  (define (sudoku-grid-givens g)
    "The number of filled cells of grid G."
    (let ((v (grid-cells g)))
      (let loop ((i 0) (n 0))
        (if (= i (vector-length v))
            n
            (loop (+ i 1) (if (zero? (vector-ref v i)) n (+ n 1)))))))

  (define (sudoku-grid-valid? g)
    "True when no digit occurs twice in any row, column or box of grid
     G.  Blanks are allowed."
    (let ((v (grid-cells g)))
      (every (lambda (unit)
               (let loop ((j 0) (seen 0))
                 (if (= j (vector-length unit))
                     #t
                     (let ((d (vector-ref v (vector-ref unit j))))
                       (cond ((zero? d) (loop (+ j 1) seen))
                             ((fx= 0 (fxand seen (fxshl 1 d)))
                              (loop (+ j 1) (fxior seen (fxshl 1 d))))
                             (else #f))))))
             (vector->list (shape-units (sudoku-grid-shape g))))))

  (define (sudoku-grid-complete? g)
    "True when grid G has no blank and satisfies the Sudoku rules."
    (and (= (sudoku-grid-givens g) (sudoku-shape-cells (sudoku-grid-shape g)))
         (sudoku-grid-valid? g)))

  (define (sudoku-grid-agrees? puzzle solution)
    "True when every filled cell of the grid PUZZLE holds the same digit
     in the grid SOLUTION."
    (and (sudoku-shape=? (sudoku-grid-shape puzzle) (sudoku-grid-shape solution))
         (every (lambda (p s) (or (zero? p) (= p s)))
                (sudoku-grid->list puzzle) (sudoku-grid->list solution))))

  (define (sudoku-grid->string g)
    "A text picture of grid G: one line per row, '.' for blanks, '|'
     between boxes of a row and a line of '-' and '+' between bands.
     Digits above 9 are written in base 36."
    (let* ((s (sudoku-grid-shape g))
           (h (sudoku-shape-box-height s))
           (w (sudoku-shape-box-width s))
           (k (sudoku-shape-size s))
           (rule (string-intersperse
                  (make-list (quotient k w) (make-string w #\-)) "+")))
      (string-intersperse
       (map (lambda (r)
              (let ((line (string-intersperse
                           (map (lambda (stack)
                                  (list->string
                                   (map (lambda (j)
                                          (let ((d (sudoku-grid-ref g r (+ (* stack w) j))))
                                            (if (zero? d)
                                                #\.
                                                (string-ref (number->string d 36) 0))))
                                        (iota w))))
                                (iota (quotient k w)))
                           "|")))
                (if (and (> r 0) (zero? (remainder r h)))
                    (string-append rule "\n" line)
                    line)))
            (iota k))
       "\n")))

  (define (string->sudoku-grid shape str)
    "The grid of SHAPE read from the string STR: the characters 1 .. 9
     (and a .. z for larger grids) are digits, '0' and '.' are blanks,
     and every other character is skipped.  This reads the output of
     sudoku-grid->string as well as a plain line of k^2 characters."
    (let* ((k (sudoku-shape-size shape))
           (entries
            (filter-map
             (lambda (ch)
               (cond ((char=? ch #\.) 0)
                     ((char-numeric? ch) (- (char->integer ch) (char->integer #\0)))
                     ((and (char-alphabetic? ch) (> k 9))
                      (+ 10 (- (char->integer (char-downcase ch)) (char->integer #\a))))
                     (else #f)))
             (string->list str))))
      (make-sudoku-grid shape entries)))

;;; ==================================================================
  ;;; Solver
  ;;; ==================================================================

  ;; Sudoku as an exact cover problem.  For a grid of size k with L = k^2
  ;; cells, the items are
  ;;
  ;;   cell i                         item i
  ;;   digit d in row r               item L   + r k + d - 1
  ;;   digit d in column c            item 2 L + c k + d - 1
  ;;   digit d in box b               item 3 L + b k + d - 1
  ;;
  ;; and the option for digit d in cell i, labelled i k + d - 1, holds the
  ;; four items it covers.  Options are listed by cell, then by digit.

  (define (sudoku-cover-options shape)
    (let* ((k (sudoku-shape-size shape))
           (L (* k k))
           (cell-row (shape-cell-row shape))
           (cell-col (shape-cell-col shape))
           (cell-box (shape-cell-box shape)))
      (append-map
       (lambda (i)
         (map (lambda (d0)
                (list (+ (* i k) d0)
                      i
                      (+ L (* (vector-ref cell-row i) k) d0)
                      (+ L L (* (vector-ref cell-col i) k) d0)
                      (+ L L L (* (vector-ref cell-box i) k) d0)))
              (iota k)))
       (iota L))))

  ;; The initial search states of a shape, one per propagation rule set.
  ;; With 'naked the search branches on cells only (when some cell is
  ;; left), so the forced moves are the cells with a single candidate;
  ;; with 'hidden it branches on any item, so a digit with a single place
  ;; in a row, column or box is forced as well.
  (define (make-cover-states shape)
    (let ((options (sudoku-cover-options shape))
          (cells (iota (sudoku-shape-cells shape))))
      `((naked . ,(make-exact-cover options branch-items: cells))
        (hidden . ,(make-exact-cover options)))))

  (define (cover-state shape rules)
    (match (assq rules (force (shape-covers shape)))
      ((_ . st) st)
      (#f (error 'sudoku-solve "unknown propagation rules" rules))))

  (define (givens-state shape cells rules)
    ;; The search state with the option of every given chosen, or #f when
    ;; two givens conflict.
    (let ((k (sudoku-shape-size shape))
          (L (sudoku-shape-cells shape)))
      (let loop ((i 0) (st (cover-state shape rules)))
        (cond ((not st) #f)
              ((= i L) st)
              ((zero? (vector-ref cells i)) (loop (+ i 1) st))
              (else (loop (+ i 1)
                          (exact-cover-choose st (+ (* i k) (vector-ref cells i) -1))))))))

  (define (labels->cells shape labels)
    (let* ((k (sudoku-shape-size shape))
           (cells (make-vector (sudoku-shape-cells shape) 0)))
      (for-each (lambda (label)
                  (vector-set! cells (quotient label k) (+ 1 (remainder label k))))
                labels)
      cells))

  (define (shuffle-list xs rng)
    (let ((v (list->vector xs)))
      (do ((i (- (vector-length v) 1) (- i 1))) ((< i 1) (vector->list v))
        (let* ((j (random-below rng (+ i 1)))
               (t (vector-ref v i)))
          (vector-set! v i (vector-ref v j))
          (vector-set! v j t)))))

  ;; The search proper.  Stops once LIMIT solutions are found.  With a
  ;; generator RNG the options of every branch are tried in random order.
  ;; Returns the number of solutions found, the first solution (a cell
  ;; vector, or #f) and the exact-cover search statistics (#f when the
  ;; givens conflict).
  (define (search-solutions shape cells rules limit rng)
    (let ((st (givens-state shape cells rules)))
      (if (not st)
          (values 0 #f #f)
          (let-values (((acc stats)
                        (exact-cover-fold
                         st
                         (lambda (labels acc)
                           (cons (+ 1 (car acc))
                                 (or (cdr acc) (labels->cells shape labels))))
                         (cons 0 #f)
                         limit: limit
                         shuffle: (and rng (lambda (xs) (shuffle-list xs rng))))))
            (values (car acc) (cdr acc) stats)))))

  (define (stats->nodes stats)
    ;; The node count: the first state and every state reached by a guess.
    (if stats (+ 1 (search-stats-guesses stats)) 0))

  (define (check-limit who limit)
    (unless (and (fixnum? limit) (fx> limit 0))
      (error who "the solution limit must be a positive integer" limit)))

  (define (sudoku-solve grid #!key (rules 'naked))
    "Solves the grid GRID.  Returns two values: the first solution found
     (a full grid), or #f when there is none, and the number of search
     nodes visited until then.  RULES chooses the propagation: 'naked
     (naked singles) or 'hidden (naked and hidden singles)."
    (let ((shape (sudoku-grid-shape grid)))
      (let-values (((count solution stats)
                    (search-solutions shape (grid-cells grid) rules 1 #f)))
        (values (and solution (SudokuGrid shape solution)) (stats->nodes stats)))))

  (define (sudoku-solve-stats grid #!key (rules 'naked))
    "The counts of the search for the first solution of GRID, as an
     association list: nodes (as returned by sudoku-solve), states (every
     search state visited, forced moves included), guesses (states
     reached by a choice among two or more digits or cells) and updates
     (placements ruled out along the way).  The updates count grows with
     the work of propagation as well as of search, so it separates
     puzzles that the node count rates the same."
    (let-values (((count solution stats)
                  (search-solutions (sudoku-grid-shape grid) (grid-cells grid) rules 1 #f)))
      (if stats
          `((nodes . ,(stats->nodes stats))
            (states . ,(search-stats-nodes stats))
            (guesses . ,(search-stats-guesses stats))
            (updates . ,(search-stats-updates stats)))
          '((nodes . 0) (states . 0) (guesses . 0) (updates . 0)))))

  (define (sudoku-count-solutions grid #!key (limit 2) (rules 'naked))
    "The number of solutions of the grid GRID, counting no further than
     LIMIT.  A second value is the number of search nodes visited."
    (check-limit 'sudoku-count-solutions limit)
    (let-values (((count solution stats)
                  (search-solutions (sudoku-grid-shape grid) (grid-cells grid)
                                    rules limit #f)))
      (values count (stats->nodes stats))))

  (define (sudoku-unique? grid #!key (rules 'naked))
    "True when the grid GRID has exactly one solution."
    (let-values (((count nodes) (sudoku-count-solutions grid limit: 2 rules: rules)))
      (= count 1)))

  ;;; ==================================================================
  ;;; Puzzles and generation
  ;;; ==================================================================

  (define (nodes? x) (or (not x) (positive-fixnum? x)))

  ;; A puzzle: the grid of givens, its unique solution, and the number of
  ;; search nodes the solver needs for it (#f when not measured).
  (define-datatype sudoku-puzzle sudoku-puzzle?
    (SudokuPuzzle (grid sudoku-grid?)
                  (solution sudoku-grid?)
                  (nodes nodes?)))

  (define (sudoku-puzzle-grid p) (cases sudoku-puzzle p (SudokuPuzzle (g s n) g)))
  (define (sudoku-puzzle-solution p) (cases sudoku-puzzle p (SudokuPuzzle (g s n) s)))
  (define (sudoku-puzzle-nodes p) (cases sudoku-puzzle p (SudokuPuzzle (g s n) n)))
  (define (sudoku-puzzle-shape p) (sudoku-grid-shape (sudoku-puzzle-grid p)))
  (define (sudoku-puzzle-givens p) (sudoku-grid-givens (sudoku-puzzle-grid p)))

  (define (make-sudoku-puzzle grid solution #!key (nodes #f))
    "A puzzle with givens GRID and solution SOLUTION, which must be a
     complete grid agreeing with GRID.  NODES is its difficulty as a
     solver node count, or #f."
    (unless (sudoku-grid-complete? solution)
      (error 'make-sudoku-puzzle "solution is not a complete grid"
             (sudoku-grid->string solution)))
    (unless (sudoku-grid-agrees? grid solution)
      (error 'make-sudoku-puzzle "givens disagree with the solution"
             (sudoku-grid->string grid)))
    (SudokuPuzzle grid solution nodes))

  (define (random-below rng n)
    ;; A uniform integer in [0, N).
    (min (- n 1) (inexact->exact (floor (* n (rng-uniform rng))))))

  (define (sudoku-random-grid shape rng)
    "A random complete grid of SHAPE, built by searching from the empty
     grid with the digits of every branching cell in random order."
    (let-values (((count solution nodes)
                  (search-solutions shape (make-vector (sudoku-shape-cells shape) 0)
                                    'naked 1 rng)))
      (SudokuGrid shape solution)))

  (define (remove-givens shape solution rng rules min-givens)
    ;; Blanks the cells of SOLUTION in random order, keeping a blank only
    ;; while the puzzle stays unique, until MIN-GIVENS givens are left or
    ;; every cell has been tried.
    (let ((cells (vector-copy solution)))
      (let loop ((order (shuffle-list (iota (vector-length cells)) rng))
                 (givens (vector-length cells)))
        (if (or (null? order) (<= givens min-givens))
            cells
            (let* ((i (car order))
                   (d (vector-ref cells i)))
              (vector-set! cells i 0)
              (let-values (((count first nodes) (search-solutions shape cells rules 2 #f)))
                (if (= count 1)
                    (loop (cdr order) (- givens 1))
                    (begin (vector-set! cells i d)
                           (loop (cdr order) givens)))))))))

  (define (sudoku-generate-puzzle shape rng #!key (rules 'naked)
                                  (min-givens 0) (max-givens #f)
                                  (min-nodes 1) (max-nodes #f)
                                  (max-tries 1000))
    "A random puzzle of SHAPE with a unique solution, drawing from the
     generator RNG.  Starting from a random complete grid, cells are
     blanked in random order as long as the solution stays unique, down
     to MIN-GIVENS givens (0: as far as possible).  The puzzle is kept
     when it has at most MAX-GIVENS givens and its solver node count
     (with propagation RULES) lies in [MIN-NODES, MAX-NODES]; #f means
     no upper bound.  Otherwise a new grid is tried, at most MAX-TRIES
     times in all."
    (let ((max-givens (or max-givens (sudoku-shape-cells shape))))
      (let try ((t 0))
        (when (>= t max-tries)
          (error 'sudoku-generate-puzzle "no puzzle found in the requested band"
                 `((min-givens . ,min-givens) (max-givens . ,max-givens)
                   (min-nodes . ,min-nodes) (max-nodes . ,max-nodes))))
        (let* ((solution (grid-cells (sudoku-random-grid shape rng)))
               (cells (remove-givens shape solution rng rules min-givens))
               (grid (SudokuGrid shape cells)))
          (let-values (((found nodes) (sudoku-solve grid rules: rules)))
            (if (and (<= (sudoku-grid-givens grid) max-givens)
                     (>= nodes min-nodes)
                     (or (not max-nodes) (<= nodes max-nodes)))
                (SudokuPuzzle grid (SudokuGrid shape solution) nodes)
                (try (+ t 1))))))))

  ;;; ==================================================================
  ;;; Augmentation
  ;;; ==================================================================

  ;; A transformation relabels the digits, reorders rows and columns,
  ;; and may transpose.  digits maps digit d to (vector-ref digits d),
  ;; with 0 kept for the blank; rows and cols give, for each row or
  ;; column of the result, the row or column of the original it comes
  ;; from.  Transposition comes after the reordering.
  (define-datatype sudoku-transform sudoku-transform?
    (SudokuTransform (shape sudoku-shape?)
                     (digits vector?)
                     (rows vector?)
                     (cols vector?)
                     (transpose? boolean?)))

  (define (permutation? xs n)
    (and (list? xs) (= (length xs) n)
         (every (lambda (x) (and (fixnum? x) (<= 0 x) (< x n))) xs)
         (= n (length (delete-duplicates xs)))))

  (define (keeps-groups? order size)
    ;; True when ORDER maps each group of SIZE consecutive positions onto
    ;; a single group: a group permutation combined with permutations
    ;; within groups.
    (let loop ((xs order))
      (or (null? xs)
          (let ((group (take xs size)))
            (and (every (lambda (x) (= (quotient x size) (quotient (car group) size)))
                        group)
                 (loop (drop xs size)))))))

  (define (make-sudoku-transform shape #!key (digits #f) (rows #f) (cols #f)
                                 (transpose? #f))
    "A transformation of grids of SHAPE.  DIGITS is a list of the k
     digits: digit d becomes the d-th element.  ROWS and COLS are
     permutations of 0 .. k-1: row r of the result is row (list-ref ROWS
     r) of the original, and likewise for columns.  Rows must stay
     within bands up to a permutation of the bands, and columns within
     stacks up to a permutation of the stacks.  TRANSPOSE? (square boxes
     only) transposes the grid after reordering.  Omitted parts are the
     identity.  Every such transformation maps valid grids to valid
     grids."
    (let* ((k (sudoku-shape-size shape))
           (h (sudoku-shape-box-height shape))
           (w (sudoku-shape-box-width shape))
           (digits (or digits (iota k 1)))
           (rows (or rows (iota k)))
           (cols (or cols (iota k))))
      (unless (and (permutation? (map (lambda (d) (- d 1)) digits) k))
        (error 'make-sudoku-transform "not a permutation of the digits" digits))
      (unless (and (permutation? rows k) (keeps-groups? rows h))
        (error 'make-sudoku-transform "row order does not keep the bands" rows))
      (unless (and (permutation? cols k) (keeps-groups? cols w))
        (error 'make-sudoku-transform "column order does not keep the stacks" cols))
      (when (and transpose? (not (= h w)))
        (error 'make-sudoku-transform "transposition needs square boxes" h w))
      (SudokuTransform shape (list->vector (cons 0 digits))
                       (list->vector rows) (list->vector cols)
                       (and transpose? #t))))

  (define (sudoku-identity-transform shape)
    "The transformation of SHAPE that changes nothing."
    (make-sudoku-transform shape))

  (define (random-group-order rng groups size permute-groups? permute-within?)
    ;; A random order of GROUPS * SIZE positions that keeps groups of SIZE
    ;; consecutive positions together.
    (let ((group-order (if permute-groups? (shuffle-list (iota groups) rng) (iota groups))))
      (append-map (lambda (g)
                    (map (lambda (j) (+ (* g size) j))
                         (if permute-within? (shuffle-list (iota size) rng) (iota size))))
                  group-order)))

  (define (random-sudoku-transform shape rng #!key (digits? #t) (rows? #t) (bands? #t)
                                   (cols? #t) (stacks? #t) (transpose? #t))
    "A random transformation of SHAPE drawn from RNG.  Each flag enables
     one kind of change: DIGITS? relabels the digits, ROWS? permutes rows
     within each band, BANDS? permutes the bands, COLS? permutes columns
     within each stack, STACKS? permutes the stacks, and TRANSPOSE?
     transposes with probability 1/2 when the boxes are square."
    (let* ((k (sudoku-shape-size shape))
           (h (sudoku-shape-box-height shape))
           (w (sudoku-shape-box-width shape)))
      (make-sudoku-transform
       shape
       digits: (if digits? (shuffle-list (iota k 1) rng) (iota k 1))
       rows: (random-group-order rng (quotient k h) h bands? rows?)
       cols: (random-group-order rng (quotient k w) w stacks? cols?)
       transpose?: (and transpose? (= h w) (< (rng-uniform rng) 0.5)))))

  (define (sudoku-transform-grid tf grid)
    "The grid GRID transformed by TF."
    (cases sudoku-transform tf
      (SudokuTransform (shape digits rows cols transpose?)
        (unless (sudoku-shape=? shape (sudoku-grid-shape grid))
          (error 'sudoku-transform-grid "transformation and grid differ in shape"))
        (let* ((k (sudoku-shape-size shape))
               (v (grid-cells grid))
               (out (make-vector (* k k))))
          (do ((r 0 (+ r 1))) ((= r k))
            (do ((c 0 (+ c 1))) ((= c k))
              (let ((r0 (if transpose? c r))
                    (c0 (if transpose? r c)))
                (vector-set! out (+ (* r k) c)
                             (vector-ref digits
                                         (vector-ref v (+ (* (vector-ref rows r0) k)
                                                          (vector-ref cols c0))))))))
          (SudokuGrid shape out)))))

  (define (sudoku-transform-puzzle tf puzzle #!key (rules 'naked))
    "The puzzle PUZZLE with its givens and solution transformed by TF.
     When PUZZLE has a node count, it is measured again with RULES on
     the new grid, since the search order depends on cell positions."
    (let ((grid (sudoku-transform-grid tf (sudoku-puzzle-grid puzzle)))
          (solution (sudoku-transform-grid tf (sudoku-puzzle-solution puzzle))))
      (SudokuPuzzle grid solution
                    (and (sudoku-puzzle-nodes puzzle)
                         (let-values (((s nodes) (sudoku-solve grid rules: rules)))
                           nodes)))))

  ;;; ==================================================================
  ;;; Symmetry classes
  ;;; ==================================================================

  ;; Two grids are equivalent when a transformation (digit relabelling,
  ;; rows within bands, bands, columns within stacks, stacks, and
  ;; transposition for square boxes) maps one onto the other.  The
  ;; canonical grid of a class is the one of its members whose cells,
  ;; read in row-major order, come first in lexicographic order, with
  ;; the digits relabelled in order of first appearance (so that digit
  ;; relabelling needs no search).
  ;;
  ;; The search fixes the transposition and the column order, then
  ;; chooses the rows one at a time.  A row choice is abandoned as soon
  ;; as the rows chosen so far, relabelled, come after the best grid
  ;; found so far, which prunes nearly every branch once a good grid is
  ;; known.

  (define (permutations xs)
    (if (null? xs)
        '(())
        (append-map (lambda (x)
                      (map (lambda (p) (cons x p)) (permutations (delete x xs))))
                    xs)))

  (define (group-orders groups size)
    ;; Every order of GROUPS * SIZE positions that keeps groups of SIZE
    ;; consecutive positions together.
    (let ((within (permutations (iota size))))
      (append-map
       (lambda (group-order)
         (let loop ((gs group-order))
           (if (null? gs)
               '(())
               (append-map (lambda (rest)
                             (map (lambda (w)
                                    (append (map (lambda (j) (+ (* (car gs) size) j)) w) rest))
                                  within))
                           (loop (cdr gs))))))
       (permutations (iota groups)))))

  (define (compare-prefix a b n)
    ;; -1, 0 or 1 as the first N entries of vector A come before, equal
    ;; or after those of vector B.
    (let loop ((i 0))
      (cond ((fx= i n) 0)
            ((fx< (vector-ref a i) (vector-ref b i)) -1)
            ((fx> (vector-ref a i) (vector-ref b i)) 1)
            (else (loop (fx+ i 1))))))

  (define (sudoku-canonical-grid grid)
    "The canonical member of the symmetry class of GRID: two grids are
     equivalent under the validity-preserving transformations (those of
     make-sudoku-transform) exactly when their canonical grids are
     equal.  The digits of the canonical grid are relabelled in order of
     first appearance."
    (let* ((shape (sudoku-grid-shape grid))
           (k (sudoku-shape-size shape))
           (h (sudoku-shape-box-height shape))
           (w (sudoku-shape-box-width shape))
           (v (grid-cells grid))
           (views (cons (lambda (r c) (vector-ref v (fx+ (fx* r k) c)))
                        (if (= h w)
                            (list (lambda (r c) (vector-ref v (fx+ (fx* c k) r))))
                            '())))
           (col-orders (map list->vector (group-orders (quotient k w) w)))
           (best #f)
           (out (make-vector (* k k) 0)))
      (define (search cell col-order row used-rows band mapping next)
        ;; Fills output row ROW; BAND is the band being filled (#f at the
        ;; start of a band), MAPPING the relabelling so far and NEXT the
        ;; next new label.
        (if (fx= row k)
            (when (or (not best) (fx< (compare-prefix out best (* k k)) 0))
              (set! best (vector-copy out)))
            (let ((candidates
                   (if (fx= 0 (fxmod row h))
                       (filter (lambda (r) (not (memv r used-rows))) (iota k))
                       (filter (lambda (r) (and (not (memv r used-rows))
                                                (fx= (fx/ r h) band)))
                               (iota k)))))
              (for-each
               (lambda (r)
                 (let ((m (vector-copy mapping)))
                   (let fill ((c 0) (next next))
                     (if (fx< c k)
                         (let ((d (cell r (vector-ref col-order c))))
                           (cond ((fx= d 0)
                                  (vector-set! out (fx+ (fx* row k) c) 0)
                                  (fill (fx+ c 1) next))
                                 ((fx> (vector-ref m d) 0)
                                  (vector-set! out (fx+ (fx* row k) c) (vector-ref m d))
                                  (fill (fx+ c 1) next))
                                 (else
                                  (vector-set! m d next)
                                  (vector-set! out (fx+ (fx* row k) c) next)
                                  (fill (fx+ c 1) (fx+ next 1)))))
                         (when (or (not best)
                                   (fx<= (compare-prefix out best (fx* (fx+ row 1) k)) 0))
                           (search cell col-order (fx+ row 1) (cons r used-rows)
                                   (fx/ r h) m next))))))
               candidates))))
      (for-each (lambda (cell)
                  (for-each (lambda (col-order)
                              (search cell col-order 0 '() #f (make-vector (+ k 1) 0) 1))
                            col-orders))
                views)
      (SudokuGrid shape best)))

  (define (sudoku-equivalent? a b)
    "True when grids A and B of the same shape are in the same symmetry
     class (see sudoku-canonical-grid)."
    (and (sudoku-shape=? (sudoku-grid-shape a) (sudoku-grid-shape b))
         (sudoku-grid=? (sudoku-canonical-grid a) (sudoku-canonical-grid b))))

  ;;; ==================================================================
  ;;; Encoding
  ;;; ==================================================================

  (define (sudoku-grid->tokens grid)
    "The token sequence of GRID: one token per cell in row-major order,
     0 for a blank and d for digit d."
    (sudoku-grid->list grid))

  (define (tokens->sudoku-grid shape tokens)
    "The grid of SHAPE whose token sequence is TOKENS."
    (make-sudoku-grid shape tokens))

  (define (sudoku-puzzle->trm-example puzzle)
    "A training example for the model: the tokens of the givens as
     input, the tokens of the solution as targets, and a mask that is 0
     on given cells and 1 on blank cells, so that only the cells to be
     found are trained on and scored."
    (let ((tokens (sudoku-grid->tokens (sudoku-puzzle-grid puzzle))))
      (make-trm-example tokens
                        (sudoku-grid->tokens (sudoku-puzzle-solution puzzle))
                        mask: (map (lambda (t) (if (zero? t) 1 0)) tokens))))

  ;;; ==================================================================
  ;;; Datasets
  ;;; ==================================================================

  (define (alist? x) (and (list? x) (every pair? x)))

  ;; A dataset: the shape, the puzzles, and an association list of the
  ;; settings that produced them (for a generated dataset, the seed and
  ;; the generator's options).
  (define-datatype sudoku-dataset sudoku-dataset?
    (SudokuDataset (shape sudoku-shape?)
                   (puzzles list?)
                   (settings alist?)))

  (define (sudoku-dataset-shape d) (cases sudoku-dataset d (SudokuDataset (s p a) s)))
  (define (sudoku-dataset-puzzles d) (cases sudoku-dataset d (SudokuDataset (s p a) p)))
  (define (sudoku-dataset-settings d) (cases sudoku-dataset d (SudokuDataset (s p a) a)))
  (define (sudoku-dataset-size d) (length (sudoku-dataset-puzzles d)))

  (define (make-sudoku-dataset shape puzzles #!key (settings '()))
    "A dataset of the puzzles PUZZLES, all of SHAPE, with the association
     list SETTINGS describing where they come from."
    (for-each (lambda (p)
                (unless (and (sudoku-puzzle? p) (sudoku-shape=? shape (sudoku-puzzle-shape p)))
                  (error 'make-sudoku-dataset "not a puzzle of the dataset's shape" p)))
              puzzles)
    (SudokuDataset shape puzzles settings))

  (define (sudoku-dataset->trm-examples d)
    "The puzzles of dataset D as training examples, in order."
    (map sudoku-puzzle->trm-example (sudoku-dataset-puzzles d)))

  (define (generate-sudoku-dataset shape count #!key (seed 0) (rules 'naked)
                                   (min-givens 0) (max-givens #f)
                                   (min-nodes 1) (max-nodes #f)
                                   (distinct? #t) (exclude #f) (max-tries 1000))
    "A dataset of COUNT puzzles of SHAPE generated by
     sudoku-generate-puzzle with the given RULES and bands, from a
     generator seeded with the integer SEED.  The same arguments always
     give the same dataset.  With DISTINCT?, a puzzle whose givens equal
     those of an earlier one is drawn again; so is a puzzle for which the
     predicate EXCLUDE (when given) is true.  Redrawn puzzles count
     towards MAX-TRIES."
    (let ((rng (make-rng seed))
          (seen (make-hash-table equal?)))
      (let loop ((n 0) (tries 0) (puzzles '()))
        (cond
         ((= n count)
          (SudokuDataset
           shape (reverse puzzles)
           `((seed . ,seed)
             (box-height . ,(sudoku-shape-box-height shape))
             (box-width . ,(sudoku-shape-box-width shape))
             (count . ,count)
             (rules . ,rules)
             (min-givens . ,min-givens)
             (max-givens . ,max-givens)
             (min-nodes . ,min-nodes)
             (max-nodes . ,max-nodes)
             (distinct . ,distinct?))))
         ((>= tries max-tries)
          (error 'generate-sudoku-dataset "too many repeated or excluded puzzles" n count))
         (else
          (let* ((p (sudoku-generate-puzzle shape rng rules: rules
                                            min-givens: min-givens max-givens: max-givens
                                            min-nodes: min-nodes max-nodes: max-nodes
                                            max-tries: max-tries))
                 (key (grid-cells (sudoku-puzzle-grid p))))
            (if (or (and distinct? (hash-table-exists? seen key))
                    (and exclude (exclude p)))
                (loop n (+ tries 1) puzzles)
                (begin
                  (hash-table-set! seen key #t)
                  (loop (+ n 1) tries (cons p puzzles))))))))))

  ;; True when X is a strictly increasing, non-empty list of positive
  ;; fixnums.
  (define (node-bands? x)
    (and (pair? x)
         (list? x)
         (every positive-fixnum? x)
         (let loop ((xs x))
           (or (null? (cdr xs))
               (and (< (car xs) (cadr xs)) (loop (cdr xs)))))))

  (define (generate-stratified-sudoku-dataset shape count node-bands
                                              #!key (seed 0) (rules 'naked)
                                              (min-givens 0) (max-givens #f)
                                              (exclude #f) (max-tries 1000))
    "A dataset of COUNT puzzles of SHAPE in equal shares from bands of
     difficulty.  NODE-BANDS is an increasing list of lower bounds on the
     solver node count (with propagation RULES): band i holds the puzzles
     with at least the i-th bound and fewer than the next one, and the
     last band has no upper bound.  When COUNT is not a multiple of the
     number of bands, the first bands get one puzzle more.  Band i is
     generated by generate-sudoku-dataset with the seed SEED + 1000 i,
     the givens bounds MIN-GIVENS and MAX-GIVENS, EXCLUDE and MAX-TRIES;
     its puzzles form one block, and the blocks come in band order.  The
     puzzles are distinct, since the bands do not overlap."
    (unless (node-bands? node-bands)
      (error 'generate-stratified-sudoku-dataset
             "node bands must be an increasing list of positive integers" node-bands))
    (let* ((k (length node-bands))
           (uppers (append (map (lambda (next) (- next 1)) (cdr node-bands)) '(#f)))
           (sizes (map (lambda (i) (+ (quotient count k) (if (< i (remainder count k)) 1 0)))
                       (iota k)))
           (blocks (map (lambda (low high size i)
                          (if (zero? size)
                              '()
                              (sudoku-dataset-puzzles
                               (generate-sudoku-dataset shape size
                                                        seed: (+ seed (* 1000 i))
                                                        rules: rules
                                                        min-givens: min-givens
                                                        max-givens: max-givens
                                                        min-nodes: low max-nodes: high
                                                        exclude: exclude
                                                        max-tries: max-tries))))
                        node-bands uppers sizes (iota k))))
      (SudokuDataset
       shape (concatenate blocks)
       `((seed . ,seed)
         (box-height . ,(sudoku-shape-box-height shape))
         (box-width . ,(sudoku-shape-box-width shape))
         (count . ,count)
         (rules . ,rules)
         (min-givens . ,min-givens)
         (max-givens . ,max-givens)
         (node-bands . ,node-bands)
         (distinct . #t)))))

    ;; File layout: one CBOR map (written as an association list) with the
  ;; format tag and version, the box dimensions, the number of puzzles,
  ;; the givens and solutions as u8vectors of n k^2 tokens each, the node
  ;; counts as a u32vector (0 for unmeasured), the givens counts as a
  ;; u16vector, and the settings.

  (define dataset-format 'nanograd-trm-sudoku-dataset)
  (define dataset-version 1)

  (define (grids->u8vector grids L)
    (let ((v (make-u8vector (* L (length grids)))))
      (let loop ((gs grids) (base 0))
        (unless (null? gs)
          (let ((cells (grid-cells (car gs))))
            (do ((i 0 (+ i 1))) ((= i L))
              (u8vector-set! v (+ base i) (vector-ref cells i))))
          (loop (cdr gs) (+ base L))))
      v))

  (define (u8vector->grids shape v n)
    (let ((L (sudoku-shape-cells shape)))
      (unless (= (u8vector-length v) (* n L))
        (error 'read-sudoku-dataset "token array has the wrong length"
               (u8vector-length v) (* n L)))
      (list-tabulate n
                     (lambda (j)
                       (make-sudoku-grid
                        shape
                        (list-tabulate L (lambda (i) (u8vector-ref v (+ (* j L) i)))))))))

  (define (write-sudoku-dataset path d)
    "Writes the dataset D to the file PATH in CBOR."
    (let* ((shape (sudoku-dataset-shape d))
           (puzzles (sudoku-dataset-puzzles d))
           (L (sudoku-shape-cells shape)))
      (when (> (sudoku-shape-size shape) 255)
        (error 'write-sudoku-dataset "digits do not fit in a byte"))
      (write-cbor-file
       path
       `((format . ,dataset-format)
         (version . ,dataset-version)
         (box-height . ,(sudoku-shape-box-height shape))
         (box-width . ,(sudoku-shape-box-width shape))
         (count . ,(length puzzles))
         (puzzles . ,(grids->u8vector (map sudoku-puzzle-grid puzzles) L))
         (solutions . ,(grids->u8vector (map sudoku-puzzle-solution puzzles) L))
         (nodes . ,(list->u32vector (map (lambda (p) (or (sudoku-puzzle-nodes p) 0))
                                         puzzles)))
         (givens . ,(list->u16vector (map sudoku-puzzle-givens puzzles)))
         (settings . ,(sudoku-dataset-settings d))))))

  (define (read-sudoku-dataset path)
    "Reads a dataset written by write-sudoku-dataset from the file PATH.
     Every puzzle is checked against its solution."
    (let* ((data (read-cbor-file path))
           (ref (lambda (key)
                  (match (assq key data)
                    ((_ . value) value)
                    (#f (error 'read-sudoku-dataset "missing entry" path key))))))
      (unless (eq? (ref 'format) dataset-format)
        (error 'read-sudoku-dataset "not a Sudoku dataset" path))
      (unless (and (fixnum? (ref 'version)) (<= 1 (ref 'version) dataset-version))
        (error 'read-sudoku-dataset "unsupported version" path (ref 'version)))
      (let* ((shape (make-sudoku-shape (ref 'box-height) (ref 'box-width)))
             (n (ref 'count))
             (grids (u8vector->grids shape (ref 'puzzles) n))
             (solutions (u8vector->grids shape (ref 'solutions) n))
             (nodes (u32vector->list (ref 'nodes))))
        (make-sudoku-dataset
         shape
         (map (lambda (g s m)
                (make-sudoku-puzzle g s nodes: (and (> m 0) m)))
              grids solutions nodes)
         settings: (ref 'settings)))))

  (define (read-sudoku-csv path shape #!key (limit #f) (measure? #f) (rules 'naked))
    "Reads puzzles of SHAPE from the CSV file PATH.  The first line names
     the columns; the columns 'question' (the givens) and 'answer' (the
     solution) hold k^2 characters each in the form read by
     string->sudoku-grid ('.' or '0' for blanks).  This is the layout of
     the Sudoku-Extreme files.  Fields may be quoted as RFC 4180
     describes; blank lines are skipped.  At most LIMIT puzzles are read
     (#f: all).  With MEASURE?, the solver node count is measured with
     RULES; otherwise it is left unset.  Returns a dataset."
    (call-with-input-file path
      (lambda (port)
        (let* ((next-record (csv-reader* port))
               (header (match (next-record)
                         ((? eof-object?) '())
                         (names (map string-trim-both names))))
               (column (lambda (name)
                         (or (list-index (lambda (h) (string=? h name)) header)
                             (error 'read-sudoku-csv "missing column" path name))))
               (qi (column "question"))
               (ai (column "answer"))
               (width (+ 1 (max qi ai))))
          (let loop ((n 0) (puzzles '()))
            (if (and limit (>= n limit))
                (csv-dataset path shape (reverse puzzles))
                (match (next-record)
                  ((? eof-object?) (csv-dataset path shape (reverse puzzles)))
                  ((or () ("")) (loop n puzzles))
                  (fields
                   (when (< (length fields) width)
                     (error 'read-sudoku-csv "record has too few fields" path fields))
                   (let* ((grid (string->sudoku-grid shape (list-ref fields qi)))
                          (solution (string->sudoku-grid shape (list-ref fields ai)))
                          (nodes (and measure?
                                      (let-values (((s m) (sudoku-solve grid rules: rules)))
                                        m))))
                     (loop (+ n 1)
                           (cons (make-sudoku-puzzle grid solution nodes: nodes)
                                 puzzles)))))))))))

  (define (csv-dataset path shape puzzles)
    (make-sudoku-dataset shape puzzles
                         settings: `((source . ,path)
                                     (box-height . ,(sudoku-shape-box-height shape))
                                     (box-width . ,(sudoku-shape-box-width shape))
                                     (count . ,(length puzzles)))))

  (define (string-trim-both s)
    (let* ((cs (string->list s))
           (cs (drop-while char-whitespace? cs))
           (cs (reverse (drop-while char-whitespace? (reverse cs)))))
      (list->string cs)))

  )

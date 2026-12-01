;;;; sudoku-traces.scm - draw the reasoning traces of a trained TRM
;;;
;;; Usage (from the project directory):
;;;
;;;   csi -s experiments/sudoku-traces.scm runs/NAME [key=value ...]
;;;
;;; Reads the traces table written by sudoku-analyze.scm (one line per
;;; cell and supervision step of a few puzzles) and the per-puzzle table
;;; of the same set, and draws with gnuplot one row per puzzle: the
;;; givens, then the network's answer after each supervision step.
;;;
;;;   - Given cells are gray.  A blank cell shows the predicted digit on a
;;;     background shaded by the probability of that digit (white: 1).
;;;   - A wrong digit is red; a cell whose digit changed since the
;;;     previous step has an orange frame.
;;;   - Above each step stands the halting probability p; the step where
;;;     the network halts (the first with p above 0.5) has a green frame.
;;;   - Above each row stand the puzzle, the reason it was picked, its
;;;     blanks and solver nodes, the first correct step, the halting step
;;;     and the number of revised cells.
;;;
;;; Writes into the run directory traces-SET.gp (the gnuplot script, with
;;; its data inline) and traces-SET.FORMAT, where SET is the suffix of the
;;; traces table: traces-fresh-bands.svg for traces-fresh-bands.tsv.
;;;
;;; Settings:
;;;   traces=FILE      the traces table in the run directory (default
;;;                    traces-fresh-bands.tsv); the per-puzzle table is
;;;                    the file of the same suffix starting with puzzles
;;;   format=svg|png|pdf  the picture format (default svg)
;;;   title="..."      the title above the rows (default: the run name
;;;                    and the table)

(import scheme
        (chicken base)
        (chicken format)
        (chicken pathname)
        (chicken port)
        (chicken process)
        (chicken process-context)
        (chicken sort)
        (chicken string)
        (srfi 1)
        matchable
        (only tabular reader*))

(define args (command-line-arguments))

(when (null? args)
  (error "give the run directory"))

(define run-dir (car args))

(define options
  (map (lambda (arg)
         (let* ((i (or (substring-index "=" arg) (error "options are key=value" arg)))
                (key (string->symbol (substring arg 0 i)))
                (value (substring arg (+ i 1))))
           (cons key (if (memq key '(traces title)) value (with-input-from-string value read)))))
       (cdr args)))

(define (option key default) (alist-ref key options eq? default))

(define traces-file (option 'traces "traces-fresh-bands.tsv"))
(define picture-format (option 'format 'svg))

(define suffix
  ;; "-fresh-bands" for traces-fresh-bands.tsv.
  (let ((stem (pathname-file traces-file)))
    (if (and (>= (string-length stem) 6) (string=? (substring stem 0 6) "traces"))
        (substring stem 6)
        (error "the traces table must be named traces*.tsv" traces-file))))

(define puzzles-file (string-append "puzzles" suffix ".tsv"))

(define title
  (option 'title (sprintf "~A, ~A" (pathname-strip-directory run-dir) traces-file)))

;;; ------------------------------------------------------------------
;;; Reading the tables
;;; ------------------------------------------------------------------

(define (read-table name)
  ;; The records of the tab-separated file NAME in the run directory, as
  ;; association lists from column names (symbols) to strings.
  (let ((records (call-with-input-file (make-pathname run-dir name)
                   (lambda (port)
                     (let ((next (reader* port delimiter: #\tab)))
                       (let loop ((acc '()))
                         (let ((r (next)))
                           (cond ((eof-object? r) (reverse acc))
                                 ((or (null? r) (equal? r '(""))) (loop acc))
                                 (else (loop (cons r acc)))))))))))
    (match records
      ((header . body)
       (let ((keys (map string->symbol header)))
         (map (lambda (r) (map cons keys r))
              (filter (lambda (r) (= (length r) (length header))) body))))
      (() (error "empty table" name)))))

(define (field key) (lambda (r) (alist-ref key r)))
(define (number key) (lambda (r) (string->number (alist-ref key r))))

(define cells (read-table traces-file))

(define puzzle-rows
  ;; The per-puzzle rows of the traced puzzles, by index.
  (let ((indices (delete-duplicates (map (number 'index) cells))))
    (filter (lambda (r) (memv ((number 'index) r) indices)) (read-table puzzles-file))))

(define order
  ;; The traced puzzles in the order of the table, with their reasons.
  (delete-duplicates (map (lambda (c) (cons ((number 'index) c) ((field 'pick) c))) cells)
                     (lambda (a b) (= (car a) (car b)))))

(define k (+ 1 (apply max (map (number 'row) cells))))
(define n-sup (apply max (map (number 'step) cells)))

(define box-height (case k ((4) 2) ((6) 2) ((9) 3) (else (error "unknown grid size" k))))
(define box-width (case k ((4) 2) ((6) 3) ((9) 3)))

;;; ------------------------------------------------------------------
;;; Layout: one row of grids per puzzle, the givens first
;;; ------------------------------------------------------------------

(define grid-gap 1.2)
(define row-gap 3.0)

(define (grid-x g) (* g (+ k grid-gap)))
(define (grid-y r) (- (* r (+ k row-gap))))

(define (cell-center g r row col)
  ;; The centre of cell (ROW, COL) of grid G in puzzle row R.
  (values (+ (grid-x g) col 0.5) (- (grid-y r) row 0.5)))

(define width (+ (grid-x n-sup) k))
(define height (* (length order) (+ k row-gap)))

;;; ------------------------------------------------------------------
;;; Data blocks
;;; ------------------------------------------------------------------

(define (puzzle-cells index)
  (filter (lambda (c) (= ((number 'index) c) index)) cells))

(define (step-cells index s)
  (filter (lambda (c) (= ((number 'step) c) s)) (puzzle-cells index)))

(define (cell-line g r c . more)
  (let-values (((x y) (cell-center g r ((number 'row) c) ((number 'col) c))))
    (string-intersperse (map ->string (append (list x y) more)) " ")))

(define (given? c) (positive? ((number 'given) c)))

(define (for-rows proc)
  ;; PROC applied to each puzzle row R and its index, appended.
  (append-map (lambda (p r) (proc r (car p))) order (iota (length order))))

(define given-lines
  ;; x y digit: given cells of every grid.
  (for-rows
   (lambda (r index)
     (append-map (lambda (g)
                   (map (lambda (c) (cell-line g r c ((field 'given) c)))
                        (filter given? (step-cells index (max g 1)))))
                 (iota (+ n-sup 1))))))

(define empty-lines
  ;; x y: blank cells of the givens grid.
  (for-rows
   (lambda (r index)
     (map (lambda (c) (cell-line 0 r c)) (remove given? (step-cells index 1))))))

(define (blank-lines keep?)
  ;; x y confidence digit: blank cells of the step grids that satisfy KEEP?.
  (for-rows
   (lambda (r index)
     (append-map (lambda (s)
                   (map (lambda (c) (cell-line s r c ((field 'confidence) c) ((field 'predicted) c)))
                        (filter (lambda (c) (and (not (given? c)) (keep? c)))
                                (step-cells index s))))
                 (iota n-sup 1)))))

(define right-lines (blank-lines (lambda (c) (string=? ((field 'wrong) c) "0"))))
(define wrong-lines (blank-lines (lambda (c) (string=? ((field 'wrong) c) "1"))))
(define changed-lines (blank-lines (lambda (c) (string=? ((field 'changed) c) "1"))))

(define (fixed x digits)
  ;; X rounded to DIGITS decimals, as a string.
  (let* ((scale (expt 10 digits))
         (n (inexact->exact (round (* x scale))))
         (part (number->string (remainder n scale))))
    (string-append (number->string (quotient n scale)) "."
                   (make-string (- digits (string-length part)) #\0) part)))

(define (step-label-lines halting?)
  ;; x y "text": the label above each step grid, for the halting steps
  ;; when HALTING? is true and for the others otherwise.
  (for-rows
   (lambda (r index)
     (filter-map
      (lambda (s)
        (let* ((cs (step-cells index s))
               (p ((number 'halt-p) (car cs)))
               (halts? (string=? ((field 'halted-here) (car cs)) "1")))
          (and (eq? halts? halting?)
               (sprintf "~A ~A \"step ~A, p ~A\""
                        (+ (grid-x s) (/ k 2.0)) (+ (grid-y r) 0.75) s (fixed p 2)))))
      (iota n-sup 1)))))

(define halt-frames
  ;; x y half-width half-height: a frame around each halting step grid.
  (for-rows
   (lambda (r index)
     (filter-map
      (lambda (s)
        (and (string=? ((field 'halted-here) (car (step-cells index s))) "1")
             (sprintf "~A ~A ~A ~A" (+ (grid-x s) (/ k 2.0)) (- (grid-y r) (/ k 2.0))
                      (+ (/ k 2.0) 0.25) (+ (/ k 2.0) 0.25))))
      (iota n-sup 1)))))

(define (row-title index pick)
  (let ((p (find (lambda (r) (= ((number 'index) r) index)) puzzle-rows)))
    (sprintf "Puzzle ~A (~A): ~A blanks, ~A solver nodes; ~A, ~A, ~A revised cells"
             index pick ((field 'blanks) p) ((field 'nodes) p)
             (let ((f ((field 'first-correct-step) p)))
               (if (string=? f "NA") "never correct" (sprintf "first correct at step ~A" f)))
             (let ((h ((number 'halt-step) p)))
               (if (> h n-sup) "never halts" (sprintf "halts at step ~A" h)))
             ((field 'revised-cells) p))))

(define title-lines
  (for-rows
   (lambda (r index)
     (list (sprintf "~A ~A \"~A\"" (grid-x 0) (+ (grid-y r) 1.9)
                    (row-title index (alist-ref index order)))))))

(define givens-lines
  (for-rows (lambda (r index) (list (sprintf "~A ~A \"givens\"" (/ k 2.0) (+ (grid-y r) 0.75))))))

(define line-segments
  ;; x y dx dy: the box boundaries and outer frame of every grid.
  (for-rows
   (lambda (r index)
     (append-map
      (lambda (g)
        (let ((x (grid-x g)) (y (grid-y r)))
          (append
           (map (lambda (i) (sprintf "~A ~A ~A 0" x (- y (* i box-height)) k))
                (iota (+ (quotient k box-height) 1)))
           (map (lambda (j) (sprintf "~A ~A 0 ~A" (+ x (* j box-width)) y (- k)))
                (iota (+ (quotient k box-width) 1))))))
      (iota (+ n-sup 1))))))

;;; ------------------------------------------------------------------
;;; The gnuplot script
;;; ------------------------------------------------------------------

(define unit 30)  ; pixels per cell

(define pixel-width (+ (* unit width) 260))
(define pixel-height (+ (* unit height) 140))

(define (screen-from-right pixels)
  ;; The screen coordinate PIXELS from the right edge of the picture.
  (- 1.0 (/ pixels (exact->inexact pixel-width))))

;; The grids end 200 pixels from the right edge; the colour bar, 15
;; pixels wide, starts 170 pixels from it and leaves the rest for its
;; tics and label, whatever the grid size.
(define right-edge (screen-from-right 200))
(define colorbox-x (screen-from-right 170))
(define colorbox-width (/ 15.0 pixel-width))

(define terminal
  (case picture-format
    ((svg) (sprintf "svg size ~A,~A dynamic font 'Helvetica,11' background rgb 'white'"
                    pixel-width pixel-height))
    ((png) (sprintf "pngcairo size ~A,~A font 'Helvetica,11'" pixel-width pixel-height))
    ((pdf) (sprintf "pdfcairo size ~Ain,~Ain font 'Helvetica,11'"
                    (/ pixel-width 100.0) (/ pixel-height 100.0)))
    (else (error "format must be svg, png or pdf" picture-format))))

(define picture-file
  (make-pathname run-dir (string-append "traces" suffix) (symbol->string picture-format)))

(define script-file (make-pathname run-dir (string-append "traces" suffix) "gp"))

(define (write-block name lines)
  (printf "$~A << EOD~%" name)
  (for-each (lambda (l) (printf "~A~%" l)) (if (null? lines) '("NaN NaN NaN NaN") lines))
  (printf "EOD~%~%"))

(with-output-to-file script-file
  (lambda ()
    (printf "# Reasoning traces: ~A~%~%" title)
    (write-block "given" given-lines)
    (write-block "empty" empty-lines)
    (write-block "right" right-lines)
    (write-block "wrong" wrong-lines)
    (write-block "changed" changed-lines)
    (write-block "steplabels" (append givens-lines (step-label-lines #f)))
    (write-block "haltlabels" (step-label-lines #t))
    (write-block "frames" halt-frames)
    (write-block "titles" title-lines)
    (write-block "lines" line-segments)
    (printf "set terminal ~A~%set output '~A'~%~%" terminal picture-file)
    (printf "set title \"~A\" font ',14'~%" title)
    (printf "unset border~%unset xtics~%unset ytics~%unset key~%")
    (printf "set lmargin 2~%set rmargin at screen ~A~%set tmargin 3~%set bmargin 4~%" right-edge)
    (printf "set xrange [-0.3:~A]~%set yrange [~A:2.6]~%set size ratio -1~%"
            (+ width 0.3) (+ (grid-y (- (length order) 1)) (- k) -0.5))
    (printf "set cbrange [0:1]~%set cbtics 0,0.2,1~%")
    (printf "set cblabel 'probability of the predicted digit'~%")
    (printf "set palette defined (0 '#54278f', 0.5 '#9e9ac8', 0.8 '#dadaeb', 1 '#ffffff')~%")
    (printf "set colorbox vertical user origin screen ~A, screen 0.3 size screen ~A, screen 0.4~%"
            colorbox-x colorbox-width)
    (printf "set label 1 \"Gray: given. Red digit: wrong. Orange frame: changed since the previous step. Green frame: the step where the network halts (p > 0.5).\" at screen 0.02, screen 0.025 font ',11'~%~%")
    (printf "plot $given using 1:2:(0.5):(0.5) with boxxyerror fs solid 1.0 border lc rgb 'gray60' lc rgb '#bdbdbd', \\~%")
    (printf "     $empty using 1:2:(0.5):(0.5) with boxxyerror fs empty border lc rgb 'gray60' lc rgb 'gray60', \\~%")
    (printf "     $right using 1:2:(0.5):(0.5):3 with boxxyerror fs solid 1.0 border lc rgb 'gray60' lc palette, \\~%")
    (printf "     $wrong using 1:2:(0.5):(0.5):3 with boxxyerror fs solid 1.0 border lc rgb 'gray60' lc palette, \\~%")
    (printf "     $changed using 1:2:(0.4):(0.4) with boxxyerror fs empty border lc rgb '#f16913' lw 2.5 lc rgb '#f16913', \\~%")
    (printf "     $lines using 1:2:3:4 with vectors nohead lw 2 lc rgb 'black', \\~%")
    (printf "     $frames using 1:2:3:4 with boxxyerror fs empty border lc rgb '#238b45' lw 3.5 lc rgb '#238b45', \\~%")
    (printf "     $given using 1:2:3 with labels font ',11', \\~%")
    (printf "     $right using 1:2:4 with labels font ',11', \\~%")
    (printf "     $wrong using 1:2:4 with labels font 'Helvetica-Bold,12' tc rgb '#cb181d', \\~%")
    (printf "     $steplabels using 1:2:3 with labels font ',11', \\~%")
    (printf "     $haltlabels using 1:2:3 with labels font ',11' tc rgb '#238b45', \\~%")
    (printf "     $titles using 1:2:3 with labels left font ',11'~%")))

(system* (sprintf "gnuplot ~A" (qs script-file)))
(printf "~A~%~A~%" script-file picture-file)

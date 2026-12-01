;;;; sudoku-plot.scm - plot adaptive thinking time of a trained TRM
;;;
;;; Usage (from the project directory):
;;;
;;;   csi -s experiments/sudoku-plot.scm runs/NAME [key=value ...]
;;;
;;; Reads a per-puzzle table written by sudoku-analyze.scm and draws three
;;; panels with gnuplot:
;;;
;;;   (a) the halting steps of each band of solver node counts, as
;;;       stacked fractions of the puzzles, with the mean halting step and
;;;       the Mann-Whitney comparison with the easiest band: P(later), the
;;;       probability that a puzzle of the band halts later than one of
;;;       the easiest band, and its one-sided p-value
;;;   (b) the halting step against the network's own first correct step,
;;;       one disc per pair with the number of puzzles, and their Spearman
;;;       correlation
;;;   (c) the mean halting step and the mean first correct step against
;;;       the solver node count, with standard errors, and the Spearman
;;;       correlation of the halting step with the node count
;;;
;;; A puzzle that never halts has halting step N_sup + 1, and a puzzle
;;; never answered correctly has first correct step N_sup + 1; both show
;;; as "none" and count as that step in the correlations.
;;;
;;; Writes into the run directory plot-SET.gp (the gnuplot script, with
;;; its data inline) and plot-SET.FORMAT, where SET is the name of the
;;; table without "puzzles": plot-fresh-bands.svg for
;;; puzzles-fresh-bands.tsv, plot.svg for puzzles.tsv.
;;;
;;; Settings:
;;;   puzzles=FILE     the table in the run directory (default
;;;                    puzzles-fresh-bands.tsv, the stratified fresh set)
;;;   bands=(B1 ...)   lower bounds of the node bands of panel (a)
;;;                    (default (1 2 3 5))
;;;   steps=(S1 ...)   lower bounds of the classes of halting steps that
;;;                    panel (a) stacks (default (1 2 3 4): steps 1, 2, 3
;;;                    and 4 or later). The last class runs to "none"; a
;;;                    bound of N_sup + 1 makes a class of its own for the
;;;                    puzzles that never halt, as in (1 3 5 7 9) for N_sup 8
;;;   min-count=N      panel (c) merges neighbouring node counts until a
;;;                    group holds at least N puzzles (default 20); a group
;;;                    with no puzzle answered correctly has no point on the
;;;                    first correct step curve
;;;   format=svg|png|pdf  the picture format (default svg)
;;;   title="..."      the title above the panels (default: the run name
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
        nanograd-trm-analysis
        (only tabular reader*))

(define args (command-line-arguments))

(when (null? args)
  (error "give the run directory"))

(define run-dir (car args))

(define options
  (map (lambda (arg)
         (let ((i (or (substring-index "=" arg) (error "options are key=value" arg))))
           (cons (string->symbol (substring arg 0 i))
                 (let ((value (substring arg (+ i 1))))
                   (if (memq (string->symbol (substring arg 0 i)) '(puzzles title))
                       value
                       (with-input-from-string value read))))))
       (cdr args)))

(define (option key default) (alist-ref key options eq? default))

(define puzzles-file (option 'puzzles "puzzles-fresh-bands.tsv"))
(define bands (option 'bands '(1 2 3 5)))
(define step-bounds (option 'steps '(1 2 3 4)))
(define min-count (option 'min-count 20))
(define picture-format (option 'format 'svg))

(define n-sup
  (alist-ref 'n-sup (with-input-from-file (make-pathname run-dir "settings.scm") read)))

(define none-step (+ n-sup 1))

(define step-colors
  '("#4c78a8" "#f58518" "#54a24b" "#e45756" "#72b7b2" "#b279a2" "#eeca3b" "#9d755d" "#bab0ac"))

(unless (and (pair? step-bounds)
             (every (lambda (s) (and (integer? s) (exact? s) (<= 1 s none-step))) step-bounds)
             (every < step-bounds (cdr step-bounds))
             (<= (length step-bounds) (length step-colors)))
  (error "steps must be increasing steps from 1 to N_sup + 1, at most 9 of them"
         step-bounds))

(define step-classes
  ;; (low high) for each class of halting steps; the last class ends at
  ;; none-step.
  (map (lambda (low next) (list low (- next 1)))
       step-bounds
       (append (cdr step-bounds) (list (+ none-step 1)))))

(define set-suffix
  ;; "-fresh-bands" for puzzles-fresh-bands.tsv, "" for puzzles.tsv.
  (let ((stem (pathname-file puzzles-file)))
    (if (and (>= (string-length stem) 7) (string=? (substring stem 0 7) "puzzles"))
        (substring stem (string-length "puzzles"))
        (string-append "-" stem))))

(define title
  (option 'title (sprintf "~A, ~A" (pathname-strip-directory run-dir) puzzles-file)))

;;; ------------------------------------------------------------------
;;; Reading the table
;;; ------------------------------------------------------------------

(define (read-records path)
  ;; All records of PATH as lists of strings, the header first.
  (call-with-input-file path
    (lambda (port)
      (let ((next (reader* port delimiter: #\tab)))
        (let loop ((records '()))
          (let ((r (next)))
            (if (eof-object? r)
                (reverse records)
                (loop (if (or (null? r) (equal? r '(""))) records (cons r records))))))))))

(define rows
  ;; One association list per puzzle: halt-step, solved?, nodes and
  ;; first-correct (none-step when never correct).
  (match (read-records (make-pathname run-dir puzzles-file))
    ((header . body)
     (let ((column (lambda (name)
                     (or (list-index (lambda (h) (string=? h name)) header)
                         (error "missing column" name puzzles-file)))))
       (let ((halt (column "halt-step")) (solved (column "solved"))
             (nodes (column "nodes")) (first-correct (column "first-correct-step")))
         (map (lambda (r)
                (let ((field (lambda (i) (list-ref r i))))
                  `((halt-step . ,(string->number (field halt)))
                    (solved? . ,(string=? (field solved) "1"))
                    (nodes . ,(string->number (field nodes)))
                    (first-correct . ,(or (string->number (field first-correct))
                                          none-step)))))
              (filter (lambda (r) (= (length r) (length header))) body)))))
    (() (error "empty table" puzzles-file))))

(define (get key) (lambda (r) (alist-ref key r)))

;;; ------------------------------------------------------------------
;;; Numbers as text
;;; ------------------------------------------------------------------

(define (fixed x digits)
  ;; X rounded to DIGITS decimals, as a string.
  (let* ((scale (expt 10 digits))
         (n (inexact->exact (round (* (abs x) scale))))
         (whole (quotient n scale))
         (part (number->string (remainder n scale))))
    (string-append (if (and (negative? x) (positive? n)) "-" "")
                   (number->string whole)
                   (if (zero? digits)
                       ""
                       (string-append "." (make-string (- digits (string-length part)) #\0)
                                      part)))))

(define (p-text p)
  ;; A p-value with two significant digits, in powers of ten below 0.001.
  (cond ((not p) "")
        ((>= p 0.001) (fixed p 3))
        ((zero? p) "0")
        (else (let* ((e (inexact->exact (floor (/ (log p) (log 10)))))
                     (m (/ p (expt 10.0 e))))
                (if (>= (string->number (fixed m 0)) 10)
                    (sprintf "1e~A" (+ e 1))
                    (sprintf "~Ae~A" (fixed m 0) e))))))

(define (step-label s) (if (= s none-step) "none" (number->string s)))

(define (step-class-label c)
  ;; "3", "3-4", "4+" (up to none-step) or "none".
  (match c
    ((low high) (cond ((= low high) (step-label low))
                      ((= high none-step) (sprintf "~A+" low))
                      (else (sprintf "~A-~A" low high))))))

;;; ------------------------------------------------------------------
;;; Panel (a): halting steps by band
;;; ------------------------------------------------------------------

(define band-rows (halting-by-band rows bands))

(define (band-name b)
  (let ((low (alist-ref 'low b)) (high (alist-ref 'high b)))
    (cond ((not high) (sprintf "~A+" low))
          ((= low high) (number->string low))
          (else (sprintf "~A-~A" low high)))))

(define (in-band? b)
  (let ((low (alist-ref 'low b)) (high (alist-ref 'high b)))
    (lambda (r) (let ((v ((get 'nodes) r))) (and (>= v low) (or (not high) (<= v high)))))))

(define (band-line b)
  ;; Band name with its size, the fraction halting in each class of
  ;; step-classes, and three labels above the bar: the mean halting step,
  ;; and P(later) and p of the comparison with the easiest band.
  (let* ((in (filter (in-band? b) rows))
         (n (length in))
         (fraction (lambda (c)
                     (match c
                       ((low high)
                        (/ (count (lambda (r) (<= low ((get 'halt-step) r) high)) in)
                           (exact->inexact n))))))
         (later (alist-ref 'later b)))
    (sprintf "\"~A (n ~A)\" ~A \"mean ~A\" \"~A\" \"~A\""
             (band-name b) n
             (string-intersperse (map (lambda (c) (->string (fraction c))) step-classes) " ")
             (fixed (alist-ref 'mean-halt-step b) 2)
             (if later (sprintf "P(later) ~A" (fixed later 2)) "")
             (if later (sprintf "p ~A" (p-text (alist-ref 'p b))) ""))))

;;; ------------------------------------------------------------------
;;; Panel (b): halting step against first correct step
;;; ------------------------------------------------------------------

(define (sort-pairs acc)
  ;; ((first-correct halt-step) count) entries as sorted
  ;; (first-correct halt-step count) lists.
  (map (lambda (e) (append (car e) (cdr e)))
       (sort acc (lambda (a b) (or (< (caar a) (caar b))
                                   (and (= (caar a) (caar b)) (< (cadar a) (cadar b))))))))

(define pair-counts
  ;; ((first-correct halt-step count) ...) for the pairs that occur.
  (let loop ((rs rows) (acc '()))
    (if (null? rs)
        (sort-pairs acc)
        (let* ((key (list ((get 'first-correct) (car rs)) ((get 'halt-step) (car rs))))
               (old (assoc key acc)))
          (loop (cdr rs)
                (if old
                    (cons (list key (+ (cadr old) 1)) (delete old acc))
                    (cons (list key 1) acc)))))))

(define rho-first
  (spearman-rho (map (get 'halt-step) rows) (map (get 'first-correct) rows)))

(define rho-nodes
  (spearman-rho (map (get 'halt-step) rows) (map (get 'nodes) rows)))

(define largest-step
  (apply max (append-map (lambda (e) (list (first e) (second e))) pair-counts)))

;;; ------------------------------------------------------------------
;;; Panel (c): means against node count
;;; ------------------------------------------------------------------

(define node-groups
  ;; Groups of neighbouring node counts with at least MIN-COUNT puzzles
  ;; each; a small remainder joins the last group.
  (let* ((counts (sort (delete-duplicates (map (get 'nodes) rows)) <))
         (of (lambda (v) (filter (lambda (r) (= ((get 'nodes) r) v)) rows))))
    (let loop ((vs counts) (current '()) (groups '()))
      (cond ((null? vs)
             (reverse (cond ((null? current) groups)
                            ((or (>= (length current) min-count) (null? groups))
                             (cons current groups))
                            (else (cons (append (car groups) current) (cdr groups))))))
            ((>= (length (append current (of (car vs)))) min-count)
             (loop (cdr vs) '() (cons (append current (of (car vs))) groups)))
            (else (loop (cdr vs) (append current (of (car vs))) groups))))))

(define (mean-and-error xs)
  ;; The mean of XS and its standard error (0 for a single value), both
  ;; inexact so that gnuplot can read them.
  (let* ((n (length xs)) (m (mean xs)))
    (values (exact->inexact m)
            (if (< n 2)
                0.0
                (exact->inexact
                 (sqrt (/ (/ (fold (lambda (x s) (+ s (* (- x m) (- x m)))) 0 xs) (- n 1))
                          n)))))))

(define (group-line g)
  ;; Mean node count, lowest and highest node count, the mean halting
  ;; step and its error, the mean first correct step and its error (over
  ;; the puzzles answered correctly; "?", gnuplot's missing value, when
  ;; there are none), and the group size.
  (let* ((nodes (map (get 'nodes) g))
         (correct (remove (lambda (s) (= s none-step)) (map (get 'first-correct) g))))
    (let-values (((h he) (mean-and-error (map (get 'halt-step) g)))
                 ((c ce) (if (null? correct) (values "?" "?") (mean-and-error correct))))
      (sprintf "~A ~A ~A ~A ~A ~A ~A ~A"
               (exact->inexact (mean nodes)) (apply min nodes) (apply max nodes)
               h he c ce (length g)))))

;;; ------------------------------------------------------------------
;;; The gnuplot script
;;; ------------------------------------------------------------------

(define picture-file
  (make-pathname run-dir (string-append "plot" set-suffix) (symbol->string picture-format)))

(define script-file (make-pathname run-dir (string-append "plot" set-suffix) "gp"))

(define terminal
  (case picture-format
    ((svg) "svg size 1650,560 dynamic font 'Helvetica,11' background rgb 'white'")
    ((png) "pngcairo size 1650,560 font 'Helvetica,11'")
    ((pdf) "pdfcairo size 16.5in,5.6in font 'Helvetica,11'")
    (else (error "format must be svg, png or pdf" picture-format))))

(define (write-block name lines)
  (printf "$~A << EOD~%" name)
  (for-each (lambda (l) (printf "~A~%" l)) lines)
  (printf "EOD~%~%"))

(with-output-to-file script-file
  (lambda ()
    (printf "# Adaptive thinking time: ~A~%~%" title)
    (write-block "bands" (map band-line band-rows))
    (write-block "pairs" (map (lambda (e) (sprintf "~A ~A ~A" (first e) (second e) (third e)))
                              pair-counts))
    (write-block "nodes" (map group-line node-groups))
    (printf "set terminal ~A~%set output '~A'~%~%" terminal picture-file)
    (printf "set multiplot layout 1,3 title \"~A (~A puzzles, N_sup ~A)\" font ',14'~%~%"
            title (length rows) n-sup)

    ;; (a)
    (printf "set title '(a) Halting step by band of solver nodes'~%")
    (printf "set style data histograms~%set style histogram rowstacked~%")
    (printf "set style fill solid 0.85 border -1~%set boxwidth 0.6~%")
    (printf "unset xlabel~%set ylabel 'fraction of puzzles'~%")
    (printf "set yrange [0:1.32]~%set ytics 0,0.2,1~%set key below horizontal maxrows 1 title 'halting step'~%")
    (let ((k (length step-classes)))
      (for-each (lambda (c i color)
                  (printf "~A~A title '~A' lc rgb '~A', \\~%"
                          (if (= i 0) "plot $bands" "     ''")
                          (if (= i 0) " using 2:xtic(1)" (sprintf " using ~A" (+ i 2)))
                          (step-class-label c) color))
                step-classes (iota k) step-colors)
      (printf "     '' using 0:(1.25):~A with labels font ',11' notitle, \\~%" (+ k 2))
      (printf "     '' using 0:(1.17):~A with labels font ',11' notitle, \\~%" (+ k 3))
      (printf "     '' using 0:(1.09):~A with labels font ',11' notitle~%~%" (+ k 4)))
    (printf "set xtics auto~%set ytics auto~%unset xtics~%set key default~%~%")

    ;; (b)
    (printf "set title sprintf('(b) Halting step against first correct step, rho %.2f', ~A)~%"
            rho-first)
    (printf "set xlabel 'first correct step'~%set ylabel 'halting step'~%")
    (printf "set xrange [0.4:~A]~%set yrange [0.4:~A]~%" (+ largest-step 0.6) (+ largest-step 0.6))
    (printf "set xtics (~A)~%set ytics (~A)~%"
            (string-intersperse
             (map (lambda (s) (sprintf "'~A' ~A" (step-label s) s)) (iota largest-step 1)) ", ")
            (string-intersperse
             (map (lambda (s) (sprintf "'~A' ~A" (step-label s) s)) (iota largest-step 1)) ", "))
    (printf "set size ratio -1~%unset key~%")
    (printf "plot x with lines dt 2 lc rgb 'gray50' notitle, \\~%")
    (printf "     $pairs using 1:2:(0.06 + 0.42 * sqrt($3) / sqrt(~A)) with circles fs solid 0.35 lc rgb '#4c78a8' notitle, \\~%"
            (apply max (map third pair-counts)))
    (printf "     $pairs using 1:2:($3 >= 50 ? sprintf('%d', $3) : '') with labels font ',11' notitle, \\~%")
    (printf "     $pairs using 1:2:($3 < 50 ? sprintf('%d', $3) : '') with labels left offset 0.9,0 font ',11' notitle~%~%")
    (printf "set size noratio~%unset xtics~%unset ytics~%set xtics auto~%set ytics auto~%~%")

    ;; (c)
    (printf "set title sprintf('(c) Mean step against solver nodes, rho(halting, nodes) %.2f', ~A)~%"
            rho-nodes)
    (printf "set xlabel 'solver nodes (group mean; vertical numbers: puzzles per group)'~%set ylabel 'mean step'~%")
    (printf "set datafile missing '?'~%")
    (printf "set logscale x~%set xrange [0.8:~A]~%set yrange [0.8:*]~%set key top left~%"
            (* 1.6 (apply max (map (lambda (g) (mean (map (get 'nodes) g))) node-groups))))
    (printf "plot $nodes using 1:4:5 with yerrorlines pt 7 lc rgb '#4c78a8' title 'halting step', \\~%")
    (printf "     $nodes using 1:6:7 with yerrorlines pt 5 lc rgb '#f58518' title 'first correct step', \\~%")
    (printf "     $nodes using 1:(0.88):8 with labels rotate by 90 font ',11' tc rgb 'gray40' title ''~%~%")
    (printf "unset multiplot~%")))

(system* (sprintf "gnuplot ~A" (qs script-file)))
(printf "~A~%~A~%" script-file picture-file)
(printf "rho(halting, first correct) ~A, rho(halting, nodes) ~A~%"
        (fixed rho-first 3) (fixed rho-nodes 3))
(for-each (lambda (b)
            (printf "band ~A: n ~A, mean ~A~A~%" (band-name b) (alist-ref 'count b)
                    (fixed (alist-ref 'mean-halt-step b) 2)
                    (if (alist-ref 'later b)
                        (sprintf ", P(later) ~A, p ~A" (fixed (alist-ref 'later b) 3)
                                 (p-text (alist-ref 'p b)))
                        "")))
          band-rows)

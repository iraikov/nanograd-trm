;;;; collapse-label.scm - label training runs as collapsed, healthy or undecided
;;;
;;; Usage (from the project directory):
;;;
;;;   csi -s experiments/collapse-label.scm RUN-DIR ... [out=PATH]
;;;
;;; A run collapses when the network gives up on the puzzles: the cross
;;; entropy settles on the uniform distribution over the k digits of a
;;; k x k grid, ln k, and the answers y become the same for every
;;; puzzle.  For each run directory this script reads settings.scm,
;;; log.tsv and, when present, states.tsv, and labels the run:
;;;
;;;   collapsed  the mean ce of the last 5 logged batches lies between
;;;              ln k - 0.02 and ln k + 0.05, and the spread of y across
;;;              puzzles (mean over supervision steps) fell below 0.07
;;;              at some diagnosed batch; without states.tsv the ce
;;;              alone decides;
;;;   healthy    the mean ce of the last 5 logged batches is below
;;;              ln k - 0.1;
;;;   undecided  otherwise.
;;;
;;; For a collapsed run the onset is the first batch from which ce
;;; stays within 0.03 of ln k to the end of the log.
;;;
;;; The spread criterion uses the smallest spread of the run, not the
;;; last one: in several collapsed runs the spread of y falls to about
;;; 0 and later rises again to 0.2 - 0.5 while ce stays at ln k and the
;;; recursion gain keeps falling.  Runs that sit at ln k because they
;;; learn slowly keep a spread above 0.09 and a gain near 1.  The upper
;;; bound on ce keeps runs that have only begun, still above ln k, out
;;; of the collapsed label.
;;;
;;; The table goes to standard output with aligned columns, and as
;;; tab-separated records to PATH (default runs/collapse/labels.tsv).
;;; Arguments that are not directories are ignored, so that a shell
;;; pattern such as runs/screen6/* may be given; directories without
;;; logged batches are skipped with a note.

(import scheme
        (chicken base)
        (chicken file)
        (chicken format)
        (chicken pathname)
        (chicken port)
        (chicken process-context)
        (chicken string)
        (srfi 1)
        matchable
        (only tabular reader* writer))

;;; Thresholds

(define recent-batches 5)        ; batches averaged for the label
(define collapse-margin 0.02)    ; collapsed: mean ce >= ln k - margin
(define collapse-ceiling 0.05)   ; collapsed: mean ce <= ln k + ceiling
(define healthy-margin 0.1)      ; healthy: mean ce < ln k - margin
(define spread-threshold 0.07)   ; collapsed: smallest y-spread below this
(define onset-margin 0.03)       ; onset: ce within margin of ln k

;;; Arguments

(define-values (options directories)
  (partition (lambda (arg) (substring-index "=" arg))
             (command-line-arguments)))

(define (option key default)
  (let loop ((options options))
    (match options
      (() default)
      ((arg . rest)
       (let ((i (substring-index "=" arg)))
         (if (string=? (substring arg 0 i) key)
             (substring arg (+ i 1))
             (loop rest)))))))

(define output-path (option "out" "runs/collapse/labels.tsv"))

(when (null? directories)
  (error "give one or more run directories"))

;;; Tab-separated files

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

(define (read-table path)
  ;; The header of PATH and its records, without an incomplete last
  ;; record (the run may still be writing the file).
  (match (read-records path)
    (() (values '() '()))
    ((header . rows)
     (values header
             (if (and (pair? rows) (< (length (last rows)) (length header)))
                 (drop-right rows 1)
                 rows)))))

(define (column header name)
  (or (list-index (lambda (h) (string=? h name)) header)
      (error "no such column" name)))

(define (numbers-of header rows name)
  ;; The values of column NAME that are numbers.
  (let ((k (column header name)))
    (filter-map (lambda (row) (string->number (list-ref row k))) rows)))

;;; Run summaries

(define (mean xs) (/ (apply + xs) (length xs)))

(define (log-series dir)
  ;; The (batch . ce) pairs of the log of DIR, in order.
  (let-values (((header rows) (read-table (make-pathname dir "log.tsv"))))
    (if (null? header)
        '()
        (let ((b (column header "batch"))
              (c (column header "ce")))
          (filter-map (lambda (row)
                        (let ((batch (string->number (list-ref row b)))
                              (ce (string->number (list-ref row c))))
                          (and batch ce (cons batch ce))))
                      rows)))))

(define (y-spreads dir)
  ;; The mean y-spread over the supervision steps of each diagnosed
  ;; batch, in order, or '() without states.tsv.
  (let ((path (make-pathname dir "states.tsv")))
    (if (not (file-exists? path))
        '()
        (let-values (((header rows) (read-table path)))
          (if (null? rows)
              '()
              (let* ((b (column header "batch"))
                     (batches (delete-duplicates (map (lambda (row) (list-ref row b)) rows))))
                (filter-map
                 (lambda (batch)
                   (let ((spreads (numbers-of header
                                              (filter (lambda (row) (string=? (list-ref row b) batch)) rows)
                                              "y-spread")))
                     (and (pair? spreads) (mean spreads))))
                 batches)))))))

(define (onset series plateau)
  ;; The first batch from which ce stays within the onset margin of the
  ;; plateau to the end of SERIES, or #f when the last ce is outside it.
  (let loop ((rows (reverse series)) (first #f))
    (match rows
      (() first)
      (((batch . ce) . rest)
       (if (<= (abs (- ce plateau)) onset-margin)
           (loop rest batch)
           first)))))

(define (label recent-ce min-spread plateau)
  (cond ((and (>= recent-ce (- plateau collapse-margin))
              (<= recent-ce (+ plateau collapse-ceiling))
              (or (not min-spread) (< min-spread spread-threshold)))
         'collapsed)
        ((< recent-ce (- plateau healthy-margin)) 'healthy)
        (else 'undecided)))

(define (run-name dir)
  ;; DIR relative to runs/, without a trailing slash.
  (let* ((dir (if (and (> (string-length dir) 1)
                       (char=? (string-ref dir (- (string-length dir) 1)) #\/))
                  (substring dir 0 (- (string-length dir) 1))
                  dir))
         (i (substring-index "runs/" dir)))
    (if i (substring dir (+ i 5)) dir)))

(define (read-settings dir)
  (let ((path (make-pathname dir "settings.scm")))
    (if (file-exists? path) (with-input-from-file path read) '())))

(define (show x)
  (cond ((not x) "-")
        ((and (number? x) (inexact? x)) (number->string x))
        (else (->string x))))

(define (fixed x digits)
  ;; X rounded to DIGITS decimals, as a string.
  (if x
      (let* ((scale (expt 10 digits))
             (r (/ (round (* x scale)) scale)))
        (number->string (exact->inexact r)))
      "-"))

(define header
  '("run" "size" "D" "n" "T" "lr" "warmup" "scale" "seed" "network" "backend"
    "batches" "last-ce" "ce-last5" "y-spread" "min-y-spread" "label" "onset"))

(define (summarize dir)
  ;; The table record of the run in DIR, or #f with a note when it has
  ;; no logged batches.
  (let ((series (if (file-exists? (make-pathname dir "log.tsv")) (log-series dir) '())))
    (if (null? series)
        (begin
          (fprintf (current-error-port) "skipping ~a: no logged batches~%" dir)
          #f)
        (let* ((settings (read-settings dir))
               (setting (lambda (key) (alist-ref key settings eq? #f)))
               (size (or (setting 'size) (error "no size in settings" dir)))
               (plateau (log size))
               (recent (mean (map cdr (take-right series (min recent-batches (length series))))))
               (spreads (y-spreads dir))
               (spread (and (pair? spreads) (last spreads)))
               (min-spread (and (pair? spreads) (apply min spreads)))
               (verdict (label recent min-spread plateau)))
          (list (run-name dir)
                (show size) (show (setting 'hidden-dim)) (show (setting 'n)) (show (setting 'T))
                (show (setting 'learning-rate)) (show (setting 'warmup))
                (show (setting 'residual-scale)) (show (setting 'model-seed))
                (show (setting 'network)) (show (setting 'backend))
                (show (car (last series)))
                (fixed (cdr (last series)) 4) (fixed recent 4) (fixed spread 4) (fixed min-spread 4)
                (symbol->string verdict)
                (if (eq? verdict 'collapsed) (show (onset series plateau)) "-"))))))

(define table
  (filter-map (lambda (dir) (and (directory-exists? dir) (summarize dir)))
              directories))

;;; Output

(define (print-aligned rows)
  (let* ((widths (map (lambda (k)
                        (apply max (map (lambda (row) (string-length (list-ref row k))) rows)))
                      (iota (length header))))
         (gaps (append (make-list (- (length widths) 1) "  ") '("")))
         (alignments (map (lambda (k)
                            (if (every (lambda (row) (string->number (list-ref row k))) (cdr rows))
                                'right
                                'left))
                          (iota (length header))))
         (write-record (writer (current-output-port) delimiter: #f
                               column-widths: (map (lambda (w g) (+ w (string-length g))) widths gaps)
                               align: alignments)))
    (for-each (lambda (row) (write-record (map string-append row gaps))) rows)))

(define (write-tsv path rows)
  (create-directory (pathname-directory path) #t)
  (with-output-to-file path
    (lambda ()
      (for-each (lambda (row)
                  (display (string-intersperse row "\t"))
                  (newline))
                rows))))

(print-aligned (cons header table))
(write-tsv output-path (cons header table))

(define (count-of verdict)
  (count (lambda (row) (string=? (list-ref row 16) verdict)) table))

(fprintf (current-error-port) "~a runs: ~a collapsed, ~a healthy, ~a undecided; written to ~a~%"
         (length table) (count-of "collapsed") (count-of "healthy") (count-of "undecided")
         output-path)

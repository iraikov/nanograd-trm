;;;; collapse-analyze.scm - which early signals predict a collapse
;;;
;;; Usage (from the project directory):
;;;
;;;   csi -s experiments/collapse-analyze.scm LABELS RUN-DIR ... [out=DIR] [until=B]
;;;
;;; LABELS is a table written by collapse-label.scm for the runs given
;;; (columns run, label and onset; the run is matched by its directory
;;; below runs/).  Each run directory holds the
;;; early.tsv, updates.tsv and sublayers.tsv of a run with health=#t.
;;; Undecided runs are left out.
;;;
;;; A signal is a numeric column of early.tsv, the mean update ratio of
;;; one parameter (update:NAME, from updates.tsv), or the spread of one
;;; part of the network (sublayer:PART, from sublayers.tsv).  For every
;;; signal and every batch up to UNTIL (default 100) the script computes
;;; the area under the ROC curve that separates the collapsed runs from
;;; the healthy ones by the signal at that batch, with its 95% interval
;;; (roc-auc-ci of the statistics egg; the collapsed runs are the
;;; positives and a higher value counts as more collapsed, so an area
;;; below 0.5 means that collapsed runs have lower values).
;;;
;;; Lead time: for each signal and direction, the threshold is the most
;;; extreme value any healthy run takes at any batch up to UNTIL (the
;;; smallest for "collapsed lower", the largest for "collapsed higher").
;;; A collapsed run is detected at the first batch where its signal goes
;;; beyond that threshold; its lead is its onset minus that batch.  No
;;; healthy run is ever detected, by construction.
;;;
;;; Writes into DIR (default runs/collapse):
;;;   signals.tsv   signal, batch, collapsed, healthy, auc, low, high
;;;   leads.tsv     signal, direction, threshold, detected, collapsed,
;;;                 detected before onset, median, smallest and largest
;;;                 lead
;;; and prints a report: for each signal the first batch at which the
;;; interval of the area excludes 0.5 by a margin (low above 0.75 or high
;;; below 0.25), and the signals ordered by the number of collapsed runs
;;; they detect before the onset.

(import scheme
        (chicken base)
        (chicken file)
        (chicken format)
        (chicken pathname)
        (chicken port)
        (chicken process-context)
        (chicken sort)
        (chicken string)
        (srfi 1)
        (srfi 69)
        matchable
        (only tabular reader* writer)
        (only statistics roc-auc-ci)
        (only (srfi 13) string-pad-right))

;;; ==================================================================
;;; Arguments
;;; ==================================================================

(define-values (options positional)
  (partition (lambda (arg) (substring-index "=" arg)) (command-line-arguments)))

(define (option key default)
  (let loop ((options options))
    (match options
      (() default)
      ((arg . rest)
       (let ((i (substring-index "=" arg)))
         (if (string=? (substring arg 0 i) key) (substring arg (+ i 1)) (loop rest)))))))

(define out-dir (option "out" "runs/collapse"))
(define until (string->number (option "until" "100")))

(when (< (length positional) 2)
  (error "give the labels table and one or more run directories"))

(define labels-path (car positional))
(define run-dirs (filter directory-exists? (cdr positional)))

;;; ==================================================================
;;; Tables
;;; ==================================================================

(define (read-table path)
  ;; The header of PATH and its records as lists of strings, without an
  ;; incomplete last record; '() and '() for a missing file.
  (if (not (file-exists? path))
      (values '() '())
      (let ((records (call-with-input-file path
                       (lambda (port)
                         (let ((next (reader* port delimiter: #\tab)))
                           (let loop ((acc '()))
                             (let ((r (next)))
                               (if (eof-object? r)
                                   (reverse acc)
                                   (loop (if (or (null? r) (equal? r '("")))
                                             acc
                                             (cons r acc)))))))))))
        (match records
          (() (values '() '()))
          ((header . rows)
           (values header (filter (lambda (r) (= (length r) (length header))) rows)))))))

(define (column header name)
  (list-index (lambda (h) (string=? h name)) header))

(define (run-key dir)
  ;; DIR relative to runs/, without a trailing slash, as collapse-label.scm
  ;; names runs.
  (let* ((dir (string-chomp dir "/"))
         (i (substring-index "runs/" dir)))
    (if i (substring dir (+ i 5)) dir)))

;;; ==================================================================
;;; Labels
;;; ==================================================================

(define labels
  ;; run key -> (label . onset)
  (let-values (((header rows) (read-table labels-path)))
    (let ((r (column header "run")) (l (column header "label")) (o (column header "onset"))
          (table (make-hash-table equal?)))
      (for-each (lambda (row)
                  (hash-table-set! table (list-ref row r)
                                   (cons (string->symbol (list-ref row l))
                                         (string->number (list-ref row o)))))
                rows)
      table)))

(define runs
  ;; (key label onset dir) for the labeled runs, undecided left out.
  (filter-map (lambda (dir)
                (let ((entry (hash-table-ref/default labels (run-key dir) #f)))
                  (cond ((not entry)
                         (printf "no label for ~A; skipped~%" dir) #f)
                        ((memq (car entry) '(collapsed healthy))
                         (list (run-key dir) (car entry) (cdr entry) dir))
                        (else #f))))
              run-dirs))

;;; ==================================================================
;;; Signals
;;; ==================================================================

;; Columns of early.tsv that are not signals.
(define non-signals '("batch" "opt-step" "ratio-max-parameter" "status" "reasons"
                      "y-rank" "z-rank" "gain" "probe-seconds"))

(define (run-signals dir)
  ;; A hash table: signal name -> list of (batch . value), for one run.
  (let ((table (make-hash-table equal?))
        (add! (lambda (table name batch value)
                (when value
                  (hash-table-update!/default table name
                                              (lambda (xs) (cons (cons batch value) xs)) '())))))
    (let-values (((header rows) (read-table (make-pathname dir "early.tsv"))))
      (let ((b (column header "batch")))
        (for-each (lambda (row)
                    (let ((batch (string->number (list-ref row b))))
                      (for-each (lambda (name value)
                                  (unless (member name non-signals)
                                    (add! table name batch (string->number value))))
                                header row)))
                  rows)))
    (let-values (((header rows) (read-table (make-pathname dir "updates.tsv"))))
      (unless (null? header)
        (let ((b (column header "batch")) (p (column header "parameter")) (m (column header "mean")))
          (for-each (lambda (row)
                      (add! table (string-append "update:" (list-ref row p))
                            (string->number (list-ref row b)) (string->number (list-ref row m))))
                    rows))))
    (let-values (((header rows) (read-table (make-pathname dir "sublayers.tsv"))))
      (unless (null? header)
        (let ((b (column header "batch")) (p (column header "part")) (s (column header "spread")))
          (for-each (lambda (row)
                      (add! table (string-append "sublayer:" (list-ref row p))
                            (string->number (list-ref row b)) (string->number (list-ref row s))))
                    rows))))
    table))

(define run-tables (map (lambda (r) (cons (car r) (run-signals (cadddr r)))) runs))

(define signal-names
  (sort (delete-duplicates (append-map (lambda (e) (hash-table-keys (cdr e))) run-tables))
        string<?))

(define (value-at key signal batch)
  (let ((series (hash-table-ref/default (cdr (assoc key run-tables)) signal '())))
    (cond ((assv batch series) => cdr) (else #f))))

(define (series-of key signal)
  ;; The (batch . value) pairs of the signal for the run, by batch.
  (sort (hash-table-ref/default (cdr (assoc key run-tables)) signal '())
        (lambda (a b) (< (car a) (car b)))))

(define collapsed-runs (filter (lambda (r) (eq? (cadr r) 'collapsed)) runs))
(define healthy-runs (filter (lambda (r) (eq? (cadr r) 'healthy)) runs))

(printf "~A runs: ~A collapsed, ~A healthy~%"
        (length runs) (length collapsed-runs) (length healthy-runs))

;;; ==================================================================
;;; Areas under the ROC curve
;;; ==================================================================

(define (fixed x digits)
  (if (not x)
      "-"
      (let* ((scale (expt 10 digits)) (y (/ (round (* x scale)) scale)))
        (number->string (exact->inexact y)))))

(define batches (iota (+ until 1)))

(define areas
  ;; (signal batch collapsed healthy auc low high) where both classes
  ;; have values.
  (append-map
   (lambda (signal)
     (filter-map
      (lambda (batch)
        (let* ((pairs (filter-map (lambda (r)
                                    (let ((v (value-at (car r) signal batch)))
                                      (and v (cons v (eq? (cadr r) 'collapsed)))))
                                  runs))
               (nc (count cdr pairs))
               (nh (- (length pairs) nc)))
          (and (> nc 1) (> nh 1)
               (let-values (((auc low high) (roc-auc-ci (map car pairs) (map cdr pairs))))
                 (list signal batch nc nh auc low high)))))
      batches))
   signal-names))

;;; ==================================================================
;;; Lead times
;;; ==================================================================

(define (median xs)
  (let* ((s (sort xs <)) (n (length s)))
    (cond ((zero? n) #f)
          ((odd? n) (list-ref s (quotient n 2)))
          (else (/ (+ (list-ref s (- (quotient n 2) 1)) (list-ref s (quotient n 2))) 2)))))

(define (leads signal direction)
  ;; (signal direction threshold detected collapsed early median min max)
  (let* ((beyond? (if (eq? direction 'lower) < >))
         (healthy-values (append-map (lambda (r)
                                       (filter-map (lambda (p) (and (<= (car p) until) (cdr p)))
                                                   (series-of (car r) signal)))
                                     healthy-runs)))
    (and (pair? healthy-values)
         (let* ((threshold (if (eq? direction 'lower)
                               (apply min healthy-values)
                               (apply max healthy-values)))
                (detections
                 (filter-map
                  (lambda (r)
                    (let ((hit (find (lambda (p) (and (<= (car p) until)
                                                      (beyond? (cdr p) threshold)))
                                     (series-of (car r) signal))))
                      (and hit (list (car r) (car hit) (caddr r)))))
                  collapsed-runs))
                (lead-times (filter-map (lambda (d) (and (caddr d) (- (caddr d) (cadr d))))
                                        detections))
                (early (count (lambda (l) (> l 0)) lead-times)))
           (list signal direction threshold (length detections) (length collapsed-runs) early
                 (median lead-times)
                 (and (pair? lead-times) (apply min lead-times))
                 (and (pair? lead-times) (apply max lead-times)))))))

(define lead-rows
  (filter-map (lambda (x) x)
              (append-map (lambda (s) (list (leads s 'lower) (leads s 'higher))) signal-names)))

;;; ==================================================================
;;; Output
;;; ==================================================================

(create-directory out-dir #t)

(define (write-table path header rows)
  (call-with-output-file path
    (lambda (port)
      (let ((w (writer port delimiter: #\tab)))
        (w header)
        (for-each (lambda (row) (w (map (lambda (x) (if (number? x) (fixed x 4) (->string x))) row)))
                  rows)))))

(write-table (make-pathname out-dir "signals.tsv")
             '("signal" "batch" "collapsed" "healthy" "auc" "low" "high")
             areas)
(write-table (make-pathname out-dir "leads.tsv")
             '("signal" "direction" "threshold" "detected" "collapsed" "before-onset"
               "median-lead" "min-lead" "max-lead")
             lead-rows)

(printf "~%First batch at which a signal separates the runs (AUC interval above 0.75 or below 0.25):~%")
(printf "~A~A~A~A~A~%" (string-pad-right "signal" 46) (string-pad-right "batch" 7)
        (string-pad-right "auc" 8) (string-pad-right "low" 8) "high")
(for-each
 (lambda (signal)
   (let ((hit (find (lambda (a) (and (equal? (car a) signal)
                                     (or (> (list-ref a 5) 0.75) (< (list-ref a 6) 0.25))))
                    areas)))
     (when hit
       (printf "~A~A~A~A~A~%" (string-pad-right signal 46)
               (string-pad-right (->string (cadr hit)) 7)
               (string-pad-right (fixed (list-ref hit 4) 3) 8)
               (string-pad-right (fixed (list-ref hit 5) 3) 8)
               (fixed (list-ref hit 6) 3)))))
 (sort signal-names
       (lambda (a b)
         (let ((first-batch (lambda (s) (let ((hit (find (lambda (x) (and (equal? (car x) s)
                                                                          (or (> (list-ref x 5) 0.75)
                                                                              (< (list-ref x 6) 0.25))))
                                                         areas)))
                                          (if hit (cadr hit) 1000000)))))
           (< (first-batch a) (first-batch b))))))

(printf "~%Signals by collapsed runs detected before the onset (threshold: no healthy run beyond it):~%")
(printf "~A~A~A~A~A~A~%" (string-pad-right "signal" 46) (string-pad-right "dir" 8)
        (string-pad-right "threshold" 12) (string-pad-right "early" 8)
        (string-pad-right "detected" 10) "median lead")
(for-each (lambda (row)
            (match row
              ((signal direction threshold detected total early med lo hi)
               (printf "~A~A~A~A~A~A~%" (string-pad-right signal 46)
                       (string-pad-right (symbol->string direction) 8)
                       (string-pad-right (fixed threshold 4) 12)
                       (string-pad-right (sprintf "~A/~A" early total) 8)
                       (string-pad-right (sprintf "~A" detected) 10)
                       (fixed med 1)))))
          (take (sort lead-rows (lambda (a b) (> (list-ref a 5) (list-ref b 5))))
                (min 25 (length lead-rows))))

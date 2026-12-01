;;;; show-log.scm - print a tab-separated run file as aligned columns
;;;
;;; Usage (from the project directory):
;;;
;;;   csi -s experiments/show-log.scm FILE [last=N] [columns=(NAME ...)]
;;;
;;; FILE is one of the tab-separated files of a run (log.tsv, eval.tsv,
;;; grads.tsv, gain.tsv, puzzles.tsv).  The first line is the header.
;;; With last=N only the last N records are shown; with columns=(...)
;;; only the named columns, in the order given.  The file may be read
;;; while a run is still writing it: an incomplete last line is left
;;; out.  Columns of numbers are aligned on the right, other columns on
;;; the left.
;;;
;;; To follow a run:
;;;
;;;   watch -n 30 csi -s experiments/show-log.scm runs/NAME/log.tsv last=20

(import scheme
        (chicken base)
        (chicken port)
        (chicken process-context)
        (chicken string)
        (srfi 1)
        (only tabular reader* writer))

(define args (command-line-arguments))

(when (null? args)
  (error "give a tab-separated file"))

(define options
  (map (lambda (arg)
         (let ((i (or (substring-index "=" arg) (error "options are key=value" arg))))
           (cons (string->symbol (substring arg 0 i))
                 (with-input-from-string (substring arg (+ i 1)) read))))
       (cdr args)))

(define (option key default) (alist-ref key options eq? default))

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

(define records (read-records (car args)))

(when (null? records)
  (error "empty file" (car args)))

(define header (car records))

(define body
  ;; The records after the header, without an incomplete last record.
  (let* ((rows (cdr records))
         (rows (if (and (pair? rows) (< (length (last rows)) (length header)))
                   (drop-right rows 1)
                   rows))
         (n (option 'last #f)))
    (if (and n (> (length rows) n)) (take-right rows n) rows)))

(define width (apply max (map length (cons header body))))

(define (pad-row row)
  (append row (make-list (- width (length row)) "")))

(define selected
  ;; Column indices to show.
  (let ((names (option 'columns #f)))
    (if names
        (map (lambda (name)
               (or (list-index (lambda (h) (string=? h (->string name))) header)
                   (error "no such column" name)))
             names)
        (iota width))))

(define table
  (map (lambda (row) (map (lambda (i) (list-ref (pad-row row) i)) selected))
       (cons header body)))

(define widths
  (map (lambda (k) (apply max (map (lambda (row) (string-length (list-ref row k))) table)))
       (iota (length selected))))

(define (numeric? s) (and (string->number s) #t))

;; Columns whose records are all numbers are aligned on the right.
(define alignments
  (map (lambda (k)
         (if (and (pair? body) (every (lambda (row) (numeric? (list-ref row k))) (cdr table)))
             'right
             'left))
       (iota (length selected))))

;; Two spaces after each column but the last; the writer pads each field
;; to its column width.
(define gaps (append (make-list (- (length widths) 1) "  ") '("")))

(define write-records
  (writer (current-output-port) delimiter: #f
          column-widths: (map (lambda (w g) (+ w (string-length g))) widths gaps)
          align: alignments))

(for-each (lambda (row) (write-records (map string-append row gaps)))
          table)

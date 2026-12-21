;;;; analysis.scm - analysing the reasoning of a TRM on Sudoku
;;;
;;; Tools for two questions about a trained model:
;;;
;;;   - Adaptive thinking: does the model spend more supervision steps on
;;;     harder puzzles?  The step at which a puzzle's halting logit first
;;;     becomes positive (from trm-evaluate) is compared with independent
;;;     measures of difficulty from the exact solver (search nodes,
;;;     placements ruled out, number of blanks) by Spearman's rank
;;;     correlation.
;;;
;;;   - Watching it reason: the predicted grid after every supervision
;;;     step (the trace of trm-evaluate) is drawn as a row of grids, with
;;;     the cells that changed since the previous step and the cells that
;;;     are wrong marked, and summarised by the first step at which the
;;;     answer is right and the number of cells revised on the way.
;;;
;;; A third tool examines the halting head itself.  Its logit q after a
;;; step predicts that the answer is solved, with probability sigmoid(q);
;;; the model halts at the first step with q > 0.  The halting report
;;; treats the head as a classifier of solved answers at each step
;;; (precision, recall, ROC area), checks whether its probabilities are
;;; calibrated, lists the problems it halts while still wrong with their
;;; margins, and shows what stricter thresholds would give.  The rank,
;;; correlation and classification statistics come from the statistics
;;; egg.
;;;
;;; Augmentation trains on symmetric variants of each training puzzle, so
;;; a test puzzle in the symmetry class of a training puzzle (see
;;; sudoku-canonical-grid) is a variant of a puzzle the model has seen.
;;; symmetry-class-overlap measures how many test puzzles are, and so
;;; how much of a test accuracy is generalisation to new puzzles.
;;;
;;; A puzzle that never halts within N_sup steps is given the halting
;;; step N_sup + 1, so that it ranks after every puzzle that halts.


(module nanograd-trm-analysis
  (
   ;; Evaluation
   sudoku-evaluate

   ;; Statistics
   pearson-r spearman-rho mean

   ;; Adaptive thinking
   halt-step-values sudoku-difficulty adaptive-thinking-report halting-by-band

   ;; Traces
   trace-of trace-summary render-trace

   ;; Halting
   halting-report

   ;; Symmetry classes
   symmetry-class-overlap
   )

  (import
   scheme
   (chicken base)
   (chicken format)
   (chicken sort)
   (chicken string)
   (srfi 1)
   (srfi 69)
   (only statistics mean ranks correlation-coefficient mann-whitney-u-test
         roc-auc-ci precision recall
         calibration-table brier-score expected-calibration-error)
   (only nanograd-trm trm-config trm-config-n-sup)
   (only nanograd-trm-train trm-evaluate)
   nanograd-trm-sudoku
   )

  ;;; ==================================================================
  ;;; Statistics
  ;;; ==================================================================

  ;; mean is the statistics egg's, exported again for the scripts.

  (define (constant? xs)
    (every (lambda (x) (= x (car xs))) xs))

  (define (pearson-r xs ys)
    "Pearson's correlation coefficient of the paired numbers XS and YS
     (correlation-coefficient of the statistics egg), or #f when there
     are fewer than two pairs or either list is constant."
    (unless (= (length xs) (length ys))
      (error 'pearson-r "lists differ in length" (length xs) (length ys)))
    (and (>= (length xs) 2)
         (not (constant? xs))
         (not (constant? ys))
         (exact->inexact (correlation-coefficient xs ys))))

  (define (spearman-rho xs ys)
    "Spearman's rank correlation of the paired numbers XS and YS: the
     Pearson correlation of their ranks (ties sharing mean ranks), or #f
     when undefined."
    (pearson-r (ranks xs) (ranks ys)))

  ;;; ==================================================================
  ;;; Evaluation
  ;;; ==================================================================

  (define (sudoku-evaluate model puzzles #!key (vars #f) (n-sup #f) (chunk 64) (trace? #f)
                           (confidence? #f) (halt-threshold 0.5) (backend 'strict) (arrays #f))
    "Evaluates MODEL on the list of sudoku-puzzle records PUZZLES, running
     trm-evaluate on chunks of at most CHUNK puzzles (with the variables
     VARS, default the model's own, and N-SUP supervision steps, default
     the configuration's; a puzzle halts at the first step whose halting
     probability exceeds HALT-THRESHOLD; BACKEND and ARRAYS, device
     arrays of the variables, as in trm-evaluate).  Scores only the blank cells.  Returns an
     association list:
       count                  number of puzzles
       cell-accuracy          blank cells right after the last step
       exact-accuracy         puzzles with every blank right after the
                              last step
       halted-exact-accuracy  the same for the prediction at each puzzle's
                              halting step (the last step when it never
                              halts)
       step-exact-accuracy    exact accuracy after each step
       halt-steps             per puzzle, the first step with a positive
                              halting logit, or #f
       halt-logits            the halting logit of every puzzle after each
                              step (a list over steps of lists over puzzles)
       step-solved            whether every blank of each puzzle is right
                              after each step, in the same layout
       mean-halt-step         the mean halting step, N-SUP + 1 for no halt
       trace                  with TRACE? true, the predicted tokens after
                              each step (a list over steps of lists over
                              puzzles); otherwise #f
       confidence             with CONFIDENCE? true, the probability of
                              each predicted token after each step, in the
                              layout of trace; otherwise #f"
    (let* ((n-sup (or n-sup (trm-config-n-sup (trm-config model))))
           (chunks (let split ((ps puzzles) (acc '()))
                     (if (null? ps)
                         (reverse acc)
                         (let ((n (min chunk (length ps))))
                           (split (drop ps n) (cons (take ps n) acc))))))
           (results (map (lambda (ps)
                           (trm-evaluate model (map sudoku-puzzle->trm-example ps)
                                         vars: vars n-sup: n-sup trace?: #t
                                         confidence?: confidence?
                                         halt-threshold: halt-threshold
                                         backend: backend arrays: arrays))
                         chunks))
           (halts (append-map (lambda (r) (alist-ref 'halt-steps r)) results))
           (by-step (lambda (key)
                      (if (null? results)
                          (make-list n-sup '())
                          (apply map append (map (lambda (r) (alist-ref key r)) results)))))
           (trace (by-step 'trace))
           (errors (map (lambda (step) (map blank-errors puzzles step)) trace))
           (final-errors (last errors))
           (blanks (apply + (map (lambda (p) (- (sudoku-shape-cells (sudoku-puzzle-shape p))
                                                (sudoku-puzzle-givens p)))
                                 puzzles)))
           (n (length puzzles))
           (ratio (lambda (a b) (if (zero? b) 0.0 (exact->inexact (/ a b))))))
      `((count . ,n)
        (cell-accuracy . ,(ratio (- blanks (apply + final-errors)) blanks))
        (exact-accuracy . ,(ratio (count zero? final-errors) n))
        (halted-exact-accuracy
         . ,(ratio (count (lambda (i h)
                            (zero? (list-ref (list-ref errors (- (or h n-sup) 1)) i)))
                          (iota n) halts)
                   n))
        (step-exact-accuracy . ,(map (lambda (es) (ratio (count zero? es) n)) errors))
        (halt-steps . ,halts)
        (halt-logits . ,(by-step 'halt-logits))
        (step-solved . ,(map (lambda (es) (map zero? es)) errors))
        (mean-halt-step . ,(and (pair? halts)
                                (exact->inexact (mean (halt-step-values halts n-sup)))))
        (trace . ,(and trace? trace))
        (confidence . ,(and confidence? (by-step 'confidence))))))

  ;;; ==================================================================
  ;;; Adaptive thinking
  ;;; ==================================================================

  (define (halt-step-values halt-steps n-sup)
    "The halting steps HALT-STEPS (from trm-evaluate) as numbers: a
     puzzle that never halted gets N-SUP + 1."
    (map (lambda (h) (or h (+ n-sup 1))) halt-steps))

  (define (sudoku-difficulty puzzle #!key (rules 'naked))
    "Difficulty measures of PUZZLE from the exact solver, as an
     association list: nodes, updates and guesses of the search for its
     solution (see sudoku-solve-stats) and the number of blanks."
    (let ((stats (sudoku-solve-stats (sudoku-puzzle-grid puzzle) rules: rules))
          (shape (sudoku-puzzle-shape puzzle)))
      `((nodes . ,(alist-ref 'nodes stats))
        (updates . ,(alist-ref 'updates stats))
        (guesses . ,(alist-ref 'guesses stats))
        (blanks . ,(- (sudoku-shape-cells shape) (sudoku-puzzle-givens puzzle))))))

  (define (blank-errors puzzle tokens)
    ;; The number of blank cells of PUZZLE whose predicted token differs
    ;; from the solution.
    (count (lambda (g s p) (and (zero? g) (not (= s p))))
           (sudoku-grid->tokens (sudoku-puzzle-grid puzzle))
           (sudoku-grid->tokens (sudoku-puzzle-solution puzzle))
           tokens))

  (define (adaptive-thinking-report puzzles evaluation n-sup #!key (rules 'naked))
    "Compares the halting steps of PUZZLES with their difficulty.
     EVALUATION is the result of trm-evaluate on the puzzles' examples, in
     the same order, with trace? true; N-SUP the number of supervision
     steps it ran.  Returns an association list:
       count           number of puzzles
       halted          number that halted within N-SUP steps
       solved          number whose final answer is right
       mean-halt-step  mean halting step (N-SUP + 1 for no halt)
       rho             Spearman correlation of the halting step with each
                       difficulty measure: an alist over nodes, updates,
                       guesses and blanks (#f where undefined)
       rho-solved      the same over the solved puzzles only
       puzzles         per puzzle: an alist of index, halt-step, solved?
                       and the difficulty measures"
    (let* ((halts (halt-step-values (alist-ref 'halt-steps evaluation) n-sup))
           (trace (or (alist-ref 'trace evaluation)
                      (error 'adaptive-thinking-report "the evaluation has no trace")))
           (final (last trace))
           (rows (map (lambda (i p h tokens)
                        `((index . ,i)
                          (halt-step . ,h)
                          (solved? . ,(zero? (blank-errors p tokens)))
                          ,@(sudoku-difficulty p rules: rules)))
                      (iota (length puzzles)) puzzles halts final))
           (measures '(nodes updates guesses blanks))
           (correlations
            (lambda (rows)
              (map (lambda (m)
                     (cons m (and (pair? rows)
                                  (spearman-rho (map (lambda (r) (alist-ref 'halt-step r)) rows)
                                                (map (lambda (r) (alist-ref m r)) rows)))))
                   measures))))
      `((count . ,(length rows))
        (halted . ,(count (lambda (h) (<= h n-sup)) halts))
        (solved . ,(count (lambda (r) (alist-ref 'solved? r)) rows))
        (mean-halt-step . ,(and (pair? halts) (exact->inexact (mean halts))))
        (rho . ,(correlations rows))
        (rho-solved . ,(correlations (filter (lambda (r) (alist-ref 'solved? r)) rows)))
        (puzzles . ,rows))))

  (define (halting-by-band rows bands #!key (measure 'nodes))
    "The halting steps of ROWS (the puzzles entry of
     adaptive-thinking-report) grouped into bands of the difficulty
     measure MEASURE.  BANDS is an increasing list of lower bounds: band i
     holds the rows with at least the i-th bound and less than the next
     one, and the last band has no upper bound.  Rows below the first
     bound are left out.  Returns one association list per band that is
     not empty:
       low, high       the bounds of the band (high #f: no upper bound)
       count, solved   the number of puzzles in the band, and of these
                       the number solved
       mean-halt-step  their mean halting step
       later           the probability that a puzzle of this band halts
                       later than one of the first non-empty band, ties
                       counting 1/2: the Mann-Whitney U divided by the
                       product of the band sizes (#f for the first band)
       p               the one-sided p-value of the Mann-Whitney test that
                       this band halts later than the first (normal
                       approximation; #f for the first band)"
    (let* ((uppers (append (map (lambda (next) (- next 1)) (cdr bands)) '(#f)))
           (groups (filter-map
                    (lambda (low high)
                      (let ((in (filter (lambda (r)
                                          (let ((v (alist-ref measure r)))
                                            (and (>= v low) (or (not high) (<= v high)))))
                                        rows)))
                        (and (pair? in) (list low high in))))
                    bands uppers))
           (steps (lambda (rs) (map (lambda (r) (alist-ref 'halt-step r)) rs)))
           (first-steps (and (pair? groups) (steps (third (car groups))))))
      (map (lambda (g k)
             (let* ((in (third g))
                    (hs (steps in)))
               (let-values (((u p) (if (zero? k)
                                       (values #f #f)
                                       (mann-whitney-u-test hs first-steps
                                                            #:tails ':positive))))
                 `((low . ,(first g))
                   (high . ,(second g))
                   (count . ,(length in))
                   (solved . ,(count (lambda (r) (alist-ref 'solved? r)) in))
                   (mean-halt-step . ,(exact->inexact (mean hs)))
                   (later . ,(and u (exact->inexact
                                     (/ u (* (length hs) (length first-steps))))))
                   (p . ,p)))))
           groups (iota (length groups)))))

    ;;; ==================================================================
  ;;; Traces
  ;;; ==================================================================

  (define (trace-of evaluation index)
    "The predicted tokens of puzzle INDEX after each supervision step, a
     list over steps, from an EVALUATION made with trace? true."
    (let ((trace (or (alist-ref 'trace evaluation)
                     (error 'trace-of "the evaluation has no trace"))))
      (map (lambda (step) (list-ref step index)) trace)))

  (define (trace-summary puzzle steps)
    "A summary of the predictions STEPS (a list over supervision steps of
     token lists) for PUZZLE, as an association list:
       errors              wrong blank cells after each step
       first-correct-step  the first step with no wrong blank cell, or #f
       changes             blank cells changed from the previous step, for
                           each step after the first
       revised-cells       blank cells whose prediction changed at least
                           once"
    (let* ((givens (sudoku-grid->tokens (sudoku-puzzle-grid puzzle)))
           (errors (map (lambda (tokens) (blank-errors puzzle tokens)) steps))
           (changed (lambda (a b)
                      (map (lambda (g x y) (and (zero? g) (not (= x y)))) givens a b)))
           (change-lists (if (null? steps) '() (map changed steps (cdr steps)))))
      `((errors . ,errors)
        (first-correct-step . ,(let ((i (list-index zero? errors))) (and i (+ i 1))))
        (changes . ,(map (lambda (cs) (count identity cs)) change-lists))
        (revised-cells . ,(if (null? change-lists)
                              0
                              (count identity
                                     (apply map (lambda flags (any identity flags))
                                            change-lists)))))))

  (define (render-trace puzzle steps #!key (per-row 6))
    "A text picture of the predictions STEPS for PUZZLE: one grid per
     supervision step, PER-ROW grids side by side.  Every cell takes two
     characters: the digit ('.' for a blank token) and a mark, '!' for a
     wrong blank cell, '*' for a blank cell changed since the previous
     step and right, ' ' otherwise.  Given cells show the given digit.
     The givens and the solution come first."
    (let* ((shape (sudoku-puzzle-shape puzzle))
           (k (sudoku-shape-size shape))
           (h (sudoku-shape-box-height shape))
           (w (sudoku-shape-box-width shape))
           (givens (sudoku-grid->tokens (sudoku-puzzle-grid puzzle)))
           (solution (sudoku-grid->tokens (sudoku-puzzle-solution puzzle)))
           (digit (lambda (d) (if (zero? d) #\. (string-ref (number->string d 36) 0))))
           (cell-text
            (lambda (i tokens previous)
              (let ((g (list-ref givens i))
                    (p (list-ref tokens i)))
                (if (positive? g)
                    (string (digit g) #\space)
                    (string (digit p)
                            (cond ((not (= p (list-ref solution i))) #\!)
                                  ((and previous (not (= p (list-ref previous i)))) #\*)
                                  (else #\space)))))))
           (grid-lines
            ;; The lines of one grid; TOKENS #f shows the givens only.
            (lambda (tokens previous)
              (append-map
               (lambda (r)
                 (let ((line (string-intersperse
                              (map (lambda (stack)
                                     (apply string-append
                                            (map (lambda (j)
                                                   (let ((i (+ (* r k) (* stack w) j)))
                                                     (if tokens
                                                         (cell-text i tokens previous)
                                                         (string (digit (list-ref givens i))
                                                                 #\space))))
                                                 (iota w))))
                                   (iota (quotient k w)))
                              "|")))
                   (if (and (> r 0) (zero? (remainder r h)))
                       (list (string-intersperse
                              (make-list (quotient k w) (make-string (* 2 w) #\-))
                              "+")
                             line)
                       (list line))))
               (iota k))))
           (panels
            (cons (cons "givens" (grid-lines #f #f))
                  (cons (cons "solution" (grid-lines solution #f))
                        (map (lambda (s tokens previous)
                               (cons (sprintf "step ~A (~A wrong)" s (blank-errors puzzle tokens))
                                     (grid-lines tokens previous)))
                             (iota (length steps) 1)
                             steps
                             (cons #f (if (null? steps) '() (drop-right steps 1)))))))
           (width (apply max (map (lambda (p)
                                    (apply max (string-length (car p))
                                           (map string-length (cdr p))))
                                  panels)))
           (pad (lambda (s) (if (>= (string-length s) width)
                                s
                                (string-append s (make-string (- width (string-length s))
                                                              #\space))))))
      (string-intersperse
       (let chunk ((ps panels) (acc '()))
         (if (null? ps)
             (reverse acc)
             (let* ((row (take ps (min per-row (length ps))))
                    (titles (string-intersperse (map (lambda (p) (pad (car p))) row) "   "))
                    (body (map (lambda (j)
                                 (string-intersperse (map (lambda (p) (pad (list-ref (cdr p) j)))
                                                          row)
                                                     "   "))
                               (iota (length (cdar row))))))
               (chunk (drop ps (length row))
                      (cons (string-intersperse (cons titles body) "\n") acc)))))
       "\n\n")))

  ;;; ==================================================================
  ;;; Halting
  ;;; ==================================================================

  (define (sigmoid q) (/ 1.0 (+ 1.0 (exp (- q)))))

  (define (inexact x) (and x (exact->inexact x)))

  (define (first-index pred xs)
    ;; The index of the first element of XS satisfying PRED, or #f.
    (list-index pred xs))

  (define (halting-report evaluation #!key (thresholds '(0.5 0.7 0.9 0.95 0.99)) (bins 10)
                          (halt-threshold 0.5))
    "Examines the halting head on EVALUATION, a result of trm-evaluate or
     sudoku-evaluate with halt-logits and step-solved.  With p =
     sigmoid(q) the probability the head gives to a solved answer,
     returns an association list:
       count        number of problems
       steps        per supervision step, an alist: step, count,
                    solved (fraction of problems solved), halting
                    (fraction with q > 0), mean-p, precision and recall
                    of q > 0 as a prediction of solved (#f when
                    undefined), auc with auc-low and auc-high (the
                    ROC area of p against solved and its 95% interval;
                    #f when all or none are solved)
       thresholds   per threshold t, an alist for the policy that halts
                    at the first step with p > t (the rule of training
                    is t = 0.5) and otherwise runs all steps: threshold,
                    exact-accuracy at the halting step, mean-halt-step
                    (N_sup + 1 for no halt), wrong-halts (halted while
                    not solved) and recoverable (of these, problems
                    solved at a later step)
       calibration  over all (step, problem) pairs: table (bins of
                    calibration-table: low high count mean-p
                    observed-fraction), brier and ece
       wrong-halts  per problem that the rule p > HALT-THRESHOLD
                    halts while not solved: index, step, q, p and
                    first-solved (the first step at which it is solved,
                    or #f)"
    (let* ((logits (alist-ref 'halt-logits evaluation))
           (solved (alist-ref 'step-solved evaluation))
           (_ (unless (and logits solved)
                (error 'halting-report "the evaluation has no halting logits")))
           (n-sup (length logits))
           (n (if (null? logits) 0 (length (car logits))))
           (probabilities (map (lambda (qs) (map sigmoid qs)) logits))
           ;; Per problem: its logits, probabilities and solved flags by step.
           (per-problem (lambda (by-step) (if (null? by-step) '() (apply map list by-step))))
           (problem-logits (per-problem logits))
           (problem-ps (per-problem probabilities))
           (problem-solved (per-problem solved))
           (step-rows
            (map (lambda (s qs ps ys)
                   (let-values (((auc low high) (roc-auc-ci ps ys)))
                     `((step . ,s)
                       (count . ,(length qs))
                       (solved . ,(inexact (/ (count identity ys) (max 1 (length ys)))))
                       (halting . ,(inexact (/ (count positive? qs) (max 1 (length qs)))))
                       (mean-p . ,(if (null? ps) #f (mean ps)))
                       (precision . ,(inexact (precision (map positive? qs) ys)))
                       (recall . ,(inexact (recall (map positive? qs) ys)))
                       (auc . ,(inexact auc))
                       (auc-low . ,(inexact low))
                       (auc-high . ,(inexact high)))))
                 (iota n-sup 1) logits probabilities solved))
           (policy
            (lambda (t)
              ;; Per problem: the halting step (#f for none) under threshold T.
              (map (lambda (ps) (let ((i (first-index (lambda (p) (> p t)) ps)))
                                  (and i (+ i 1))))
                   problem-ps)))
           (threshold-rows
            (map (lambda (t)
                   (let* ((halts (policy t))
                          (solved-at (map (lambda (h ys) (list-ref ys (- (or h n-sup) 1)))
                                          halts problem-solved))
                          (wrong (filter-map (lambda (h ok ys)
                                               (and h (not ok) (cons h ys)))
                                             halts solved-at problem-solved)))
                     `((threshold . ,t)
                       (exact-accuracy . ,(inexact (/ (count identity solved-at) (max 1 n))))
                       (mean-halt-step
                        . ,(and (pair? halts)
                                (exact->inexact (mean (halt-step-values halts n-sup)))))
                       (wrong-halts . ,(length wrong))
                       (recoverable . ,(count (lambda (w) (any identity (drop (cdr w) (car w))))
                                              wrong)))))
                 thresholds))
           (all-ps (append-map identity probabilities))
           (all-ys (append-map identity solved))
           (wrong-halts
            (filter-map (lambda (i qs ps ys h)
                          (and h (not (list-ref ys (- h 1)))
                               `((index . ,i)
                                 (step . ,h)
                                 (q . ,(list-ref qs (- h 1)))
                                 (p . ,(list-ref ps (- h 1)))
                                 (first-solved . ,(let ((k (first-index identity ys)))
                                                    (and k (+ k 1)))))))
                        (iota n) problem-logits problem-ps problem-solved
                        (policy halt-threshold))))
      `((count . ,n)
        (steps . ,step-rows)
        (thresholds . ,threshold-rows)
        (calibration
         . ((table . ,(if (null? all-ps) '() (calibration-table all-ps all-ys #:bins bins)))
            (brier . ,(and (pair? all-ps) (inexact (brier-score all-ps all-ys))))
            (ece . ,(and (pair? all-ps)
                         (inexact (expected-calibration-error all-ps all-ys #:bins bins))))))
        (wrong-halts . ,wrong-halts))))

  ;;; ==================================================================
  ;;; Symmetry classes
  ;;; ==================================================================

  (define (symmetry-class-overlap training puzzles)
    "Compares the symmetry classes (sudoku-canonical-grid) of the list of
     puzzles PUZZLES with those of the list TRAINING.  Returns an
     association list:
       training-classes  number of classes among the training puzzles
       classes           number of classes among PUZZLES
       shared-classes    classes of PUZZLES that occur in training
       in-training       number of PUZZLES whose class occurs in training
       seen              per puzzle of PUZZLES, #t when its class occurs
                         in training"
    (let ((key (lambda (p) (sudoku-grid->tokens (sudoku-canonical-grid (sudoku-puzzle-grid p)))))
          (known (make-hash-table equal?))
          (classes (make-hash-table equal?)))
      (for-each (lambda (p) (hash-table-set! known (key p) #t)) training)
      (let ((seen (map (lambda (p)
                         (let ((k (key p)))
                           (hash-table-set! classes k #t)
                           (hash-table-exists? known k)))
                       puzzles)))
        `((training-classes . ,(hash-table-size known))
          (classes . ,(hash-table-size classes))
          (shared-classes . ,(count (lambda (k) (hash-table-exists? known k))
                                    (hash-table-keys classes)))
          (in-training . ,(count identity seen))
          (seen . ,seen)))))

)

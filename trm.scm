;;;; trm.scm - the Tiny Recursive Model
;;;
;;; The Tiny Recursive Model (TRM; Jolicoeur-Martineau, "Less is More:
;;; Recursive Reasoning with Tiny Networks", 2025) solves a problem given
;;; as a sequence of L tokens by refining two states of shape (L, D)
;;; with one small network:
;;;
;;;   x  the embedded problem tokens, fixed during the recursion
;;;   y  the current answer, decoded to tokens by an output head
;;;   z  a latent reasoning state
;;;
;;; One latent recursion updates the latent state n times from the
;;; input, the answer and itself, then updates the answer from the
;;; answer and the latent state alone:
;;;
;;;   repeat n times:  z = net(x + y + z)
;;;   y = net(y + z)
;;;
;;; A deep recursion runs T latent recursions.  The first T - 1 run
;;; without gradients; only the last one builds a backward graph, so
;;; training learns from the last recursion while the earlier ones move
;;; the states toward a solution at the cost of a forward pass.  The
;;; deep recursion returns the final states cut from the graph, the
;;; output logits and the halting logit.  Training (deep supervision)
;;; calls it up to N_sup times per example, carrying the states from one
;;; call to the next.
;;;
;;; The network is a stack of blocks built from the layer specs of
;;; nanograd-spec and nanograd-blocks; this module adds no network
;;; computation of its own.  Each block is either an MLP-Mixer block
;;; (token-mixing and channel-mixing SwiGLU networks) or a transformer
;;; block (self-attention with rotary position embedding and a SwiGLU
;;; network).  Both follow the reference configuration: residual
;;; connections with normalization after the addition, RMSNorm without
;;; weight (epsilon 1e-5), no biases, LeCun normal initialization, and
;;; SwiGLU hidden sizes of round(expansion * size * 2/3) rounded up to a
;;; multiple of a fixed number.
;;;
;;; Around the network sit three more specs: a token embedding scaled
;;; by sqrt(D), an output head mapping each position of y to vocabulary
;;; logits, and a halting head reading position 0 of y.  The halting
;;; head starts with weight 0 and bias -5, so a new model predicts
;;; "continue".
;;;
;;; All variables of a model form one variable tree:
;;;
;;;   params  embedding  (table)
;;;           net        (block0 ...) (block1 ...) ...
;;;           lm-head    (weight)
;;;           q-head     (weight) (bias)
;;;   state   y-init, z-init: the fixed initial answer and latent
;;;           state, vectors of length D repeated over the L positions
;;;
;;; Every computing operation takes the variables to use as the keyword
;;; vars:, by default the model's own.  Detached recursions pass views
;;; of the variables cut from the graph, and evaluation can pass an
;;; averaged copy of the parameters with the same names.
;;;
;;; The model works on one problem or on a batch of B problems at once.
;;; A problem is a list of L token ids, and x, y and z have shape (L, D);
;;; a batch is a list of B such lists, and x, y and z have shape
;;; (B, L, D).  The problems of a batch do not interact: token mixing
;;; and attention act within each problem.

(module nanograd-trm
  (
   ;; Configuration
   trm-configuration trm-config? make-trm-config trm-config->alist
   alist->trm-config
   trm-config-vocab-size trm-config-seq-len trm-config-hidden-dim
   trm-config-n-layers trm-config-n trm-config-T trm-config-n-sup
   trm-config-network trm-config-dtype trm-config-n-heads
   trm-config-expansion trm-config-multiple-of
   trm-token-hidden-dim trm-channel-hidden-dim
   trm-parameter-count

   ;; Model
   make-trm trm? trm-config trm-vars trm-network-spec
   trm-embed trm-initial-state
   trm-latent-recursion trm-deep-recursion trm-deep-recursion/history
   trm-output-logits trm-halt-logit
   )

  (import
   scheme
   (chicken base)
   (chicken format)
   (srfi 1)
   (srfi 4)
   yasos
   datatype
   nanograd-autograd
   nanograd-spec
   (only nanograd-layer make-dense-spec make-sequential-spec)
   (only nanograd-blocks make-embedding-spec swiglu-hidden-dim)
   (only nanograd-mlp-mixer make-mixer-block-spec)
   (only nanograd-transformer make-transformer-block-spec make-rope-embedding
         slice-columns)
   (only nanograd-gradient-detach detach)
   )

  ;;; ==================================================================
  ;;; Configuration
  ;;; ==================================================================

  (define (positive-integer? x) (and (integer? x) (exact? x) (positive? x)))
  (define (positive-real? x) (and (real? x) (positive? x)))
  (define (network-kind? x) (memq x '(mixer attention)))
  (define (dtype? x) (memq x '(f32 f64)))

  ;; The configuration of a model:
  ;;   vocab-size   number of token ids
  ;;   seq-len      L, tokens per problem
  ;;   hidden-dim   D, width of x, y and z
  ;;   n-layers     blocks in the network
  ;;   n            latent updates per latent recursion
  ;;   T            latent recursions per deep recursion
  ;;   n-sup        deep recursions per example in training (N_sup)
  ;;   network      'mixer or 'attention
  ;;   dtype        'f32 or 'f64
  ;;   n-heads      attention heads (attention network only)
  ;;   expansion    SwiGLU expansion factor
  ;;   multiple-of  SwiGLU hidden sizes are rounded up to a multiple of it
  (define-datatype trm-configuration trm-config?
    (TRMConfig (vocab-size positive-integer?)
               (seq-len positive-integer?)
               (hidden-dim positive-integer?)
               (n-layers positive-integer?)
               (n positive-integer?)
               (T positive-integer?)
               (n-sup positive-integer?)
               (network network-kind?)
               (dtype dtype?)
               (n-heads positive-integer?)
               (expansion positive-real?)
               (multiple-of positive-integer?)))

  (define (make-trm-config vocab-size seq-len
                           #!key
                           (hidden-dim 512)
                           (n-layers 2)
                           (n 6)
                           (T 3)
                           (n-sup 16)
                           (network 'mixer)
                           (dtype 'f32)
                           (n-heads 8)
                           (expansion 4)
                           (multiple-of 256))
    "A model configuration for problems of SEQ-LEN tokens with ids below
     VOCAB-SIZE.  The defaults are the reference values for Sudoku:
     D = 512, two blocks, n = 6, T = 3, N_sup = 16, the MLP-Mixer
     network, and SwiGLU expansion 4 with hidden sizes rounded up to a
     multiple of 256.  The attention network needs HIDDEN-DIM divisible
     by N-HEADS, with an even head size."
    (when (and (eq? network 'attention)
               (not (zero? (modulo hidden-dim n-heads))))
      (error 'make-trm-config "hidden-dim must be divisible by n-heads"
             hidden-dim n-heads))
    (TRMConfig vocab-size seq-len hidden-dim n-layers n T n-sup
               network dtype n-heads expansion multiple-of))

  (define (trm-config->alist config)
    "CONFIG as an association list from field names to values, the form
     kept in checkpoints."
    (cases trm-configuration config
      (TRMConfig (vocab-size seq-len hidden-dim n-layers n T n-sup
                  network dtype n-heads expansion multiple-of)
        `((vocab-size . ,vocab-size)
          (seq-len . ,seq-len)
          (hidden-dim . ,hidden-dim)
          (n-layers . ,n-layers)
          (n . ,n)
          (T . ,T)
          (n-sup . ,n-sup)
          (network . ,network)
          (dtype . ,dtype)
          (n-heads . ,n-heads)
          (expansion . ,expansion)
          (multiple-of . ,multiple-of)))))

  (define (alist->trm-config alist)
    "The configuration whose trm-config->alist is ALIST."
    (let ((field (lambda (key)
                   (let ((entry (assq key alist)))
                     (unless entry
                       (error 'alist->trm-config "missing configuration field" key))
                     (cdr entry)))))
      (make-trm-config (field 'vocab-size) (field 'seq-len)
                       hidden-dim: (field 'hidden-dim)
                       n-layers: (field 'n-layers)
                       n: (field 'n)
                       T: (field 'T)
                       n-sup: (field 'n-sup)
                       network: (field 'network)
                       dtype: (field 'dtype)
                       n-heads: (field 'n-heads)
                       expansion: (field 'expansion)
                       multiple-of: (field 'multiple-of))))

  (define (config-field config key)
    (cdr (assq key (trm-config->alist config))))

  (define (trm-config-vocab-size c) (config-field c 'vocab-size))
  (define (trm-config-seq-len c) (config-field c 'seq-len))
  (define (trm-config-hidden-dim c) (config-field c 'hidden-dim))
  (define (trm-config-n-layers c) (config-field c 'n-layers))
  (define (trm-config-n c) (config-field c 'n))
  (define (trm-config-T c) (config-field c 'T))
  (define (trm-config-n-sup c) (config-field c 'n-sup))
  (define (trm-config-network c) (config-field c 'network))
  (define (trm-config-dtype c) (config-field c 'dtype))
  (define (trm-config-n-heads c) (config-field c 'n-heads))
  (define (trm-config-expansion c) (config-field c 'expansion))
  (define (trm-config-multiple-of c) (config-field c 'multiple-of))

  (define (trm-token-hidden-dim config)
    "Hidden size of the token-mixing SwiGLU network of the mixer blocks,
     computed from the sequence length."
    (swiglu-hidden-dim (trm-config-seq-len config) (trm-config-expansion config)
                       multiple-of: (trm-config-multiple-of config)))

  (define (trm-channel-hidden-dim config)
    "Hidden size of the SwiGLU network over the D features, used by
     both kinds of block."
    (swiglu-hidden-dim (trm-config-hidden-dim config) (trm-config-expansion config)
                       multiple-of: (trm-config-multiple-of config)))

  (define (trm-parameter-count config)
    "The number of trainable scalars of a model with CONFIG.  With
     V = vocab-size, L = seq-len, D = hidden-dim, Ht and Hc the token and
     channel SwiGLU hidden sizes, each block has
       mixer:      3 L Ht + 3 D Hc
       attention:  4 D^2 + 3 D Hc
     and the model has V D (embedding) + n-layers * block + D V (output
     head) + D + 1 (halting head).  The initial states are not
     trainable and not counted."
    (let* ((V (trm-config-vocab-size config))
           (L (trm-config-seq-len config))
           (D (trm-config-hidden-dim config))
           (Hc (trm-channel-hidden-dim config))
           (block (case (trm-config-network config)
                    ((mixer) (+ (* 3 L (trm-token-hidden-dim config)) (* 3 D Hc)))
                    ((attention) (+ (* 4 D D) (* 3 D Hc))))))
      (+ (* V D) (* (trm-config-n-layers config) block) (* D V) D 1)))

  ;;; ==================================================================
  ;;; Specs
  ;;; ==================================================================

  ;; RMSNorm epsilon of the reference code.
  (define norm-eps 1e-5)

  (define (block-name i)
    (string->symbol (format #f "block~A" i)))

  (define (make-network-spec config)
    "The recursion network of CONFIG: n-layers blocks applied in order,
     each mapping (L, D) to (L, D)."
    (let* ((L (trm-config-seq-len config))
           (D (trm-config-hidden-dim config))
           (dtype (trm-config-dtype config))
           (heads (trm-config-n-heads config))
           (Hc (trm-channel-hidden-dim config))
           (rope (and (eq? (trm-config-network config) 'attention)
                      (make-rope-embedding L (quotient D heads)
                                           base: 10000.0 dtype: dtype)))
           (block
            (lambda (i)
              (case (trm-config-network config)
                ((mixer)
                 (make-mixer-block-spec L D
                                        token-mlp: 'swiglu
                                        channel-mlp: 'swiglu
                                        token-hidden-dim: (trm-token-hidden-dim config)
                                        channel-hidden-dim: Hc
                                        use-bias: #f
                                        norm: 'rmsnorm
                                        learnable-norm: #f
                                        norm-position: 'post
                                        eps: norm-eps
                                        init: 'lecun-normal
                                        dtype: dtype
                                        name: (block-name i)))
                ((attention)
                 (make-transformer-block-spec D heads Hc
                                              rope: rope
                                              causal?: #f
                                              use-bias: #f
                                              learnable-norm: #f
                                              norm-position: 'post
                                              eps: norm-eps
                                              init: 'lecun-normal
                                              dtype: dtype
                                              name: (block-name i)))))))
      (make-sequential-spec (map block (iota (trm-config-n-layers config)))
                            name: 'net)))

  ;;; ==================================================================
  ;;; Initial states
  ;;; ==================================================================

  (define (make-initial-state-vector D dtype rng)
    "A fixed initial state of length D: standard normal values truncated
     at two deviations, not trainable."
    (make-sampled-tensor (list D) dtype (lambda () (rng-truncated-normal rng 2.0))
                         requires-grad?: #f))

  (define (repeat-rows v rows)
    "The (ROWS, D) tensor whose every row is the vector V of length D,
     without gradients."
    (let* ((dtype (tensor-dtype v))
           (d (car (tensor-shape v)))
           (src (tensor-data v))
           (out (case dtype
                  ((f32) (make-f32vector (* rows d)))
                  ((f64) (make-f64vector (* rows d))))))
      (do ((i 0 (+ i 1))) ((= i rows))
        (do ((j 0 (+ j 1))) ((= j d))
          (case dtype
            ((f32) (f32vector-set! out (+ (* i d) j) (f32vector-ref src j)))
            ((f64) (f64vector-set! out (+ (* i d) j) (f64vector-ref src j))))))
      (make-base-tensor out (list rows d) dtype #f)))

  ;;; ==================================================================
  ;;; Model
  ;;; ==================================================================

  (define-predicate trm?)
  (define-operation (trm-config trm))
  (define-operation (trm-vars trm))
  (define-operation (trm-network-spec trm))
  (define-operation (trm-embed trm . arguments))
  (define-operation (trm-initial-state trm . arguments))
  (define-operation (trm-latent-recursion trm . arguments))
  (define-operation (trm-deep-recursion trm . arguments))
  (define-operation (trm-deep-recursion/history trm . arguments))
  (define-operation (trm-output-logits trm . arguments))
  (define-operation (trm-halt-logit trm . arguments))

  (define (output-of spec vars x)
    "The output of the stateless child SPEC of the model on X, with its
     variables taken from the model variables VARS."
    (let-values (((y state) (layer-apply spec (child-vars vars (spec-name spec)) x)))
      y))

  (define (make-trm config #!key (rng #f) (vars #f))
    "A Tiny Recursive Model with the configuration CONFIG (see
     make-trm-config).

     Its variables are VARS when given, a tree as returned by trm-vars
     (for example loaded from a checkpoint); otherwise they are drawn
     fresh from RNG, a generator from make-rng, or from CHICKEN's global
     generator when RNG is #f.

     Operations (each computing operation accepts vars: to compute with
     other variables of the same names and shapes).  Shapes are given
     for one problem; for a batch of B problems each gains a leading
     axis B, and the halting logits have shape (B).

       (trm-embed trm tokens)            embedded input x, (L, D); TOKENS
                                         is a list of L ids, or a list
                                         of B such lists
       (trm-initial-state trm)           y_init and z_init, two (L, D)
                                         tensors without gradients;
                                         batch-size: B gives (B, L, D)
       (trm-latent-recursion trm x y z)  new y and z, with gradients
       (trm-deep-recursion trm x y z)    detached y and z, logits (L, V)
                                         and halting logit (1)
       (trm-deep-recursion/history trm x y z)
                                         as trm-deep-recursion, with a
                                         fifth value: the n latent
                                         states of the last recursion,
                                         oldest first, with gradients
       (trm-output-logits trm y)         logits (L, V)
       (trm-halt-logit trm y)            halting logit (1); positive
                                         means halt
       (parameters trm)                  trainable tensors, in tree order
       (zero-grad-layer! trm)            clears their gradients
       (trm-config trm), (trm-vars trm), (trm-network-spec trm)"
    (unless (trm-config? config)
      (error 'make-trm "not a TRM configuration" config))
    (let* ((V (trm-config-vocab-size config))
           (L (trm-config-seq-len config))
           (D (trm-config-hidden-dim config))
           (n (trm-config-n config))
           (T (trm-config-T config))
           (dtype (trm-config-dtype config))
           (embedding (make-embedding-spec V D init: 'lecun-normal
                                           scale: (sqrt (exact->inexact D))
                                           dtype: dtype name: 'embedding))
           (net-spec (make-network-spec config))
           (lm-head (make-dense-spec D V use-bias: #f init: 'lecun-normal
                                     dtype: dtype name: 'lm-head))
           (q-head (make-dense-spec D 1 init: 'zeros bias-init: -5.0
                                    dtype: dtype name: 'q-head))
           (live-vars
            (cond ((not vars)
                   (let* ((params (vars-params
                                   (init-children (list embedding net-spec lm-head q-head)
                                                  rng)))
                          (y-init (make-initial-state-vector D dtype rng))
                          (z-init (make-initial-state-vector D dtype rng)))
                     (make-vars params (list (cons 'y-init y-init)
                                             (cons 'z-init z-init)))))
                  ((vars? vars) vars)
                  (else (error 'make-trm "not a variables tree" vars)))))

      ;; The network applied to h.
      (define (net vars h)
        (output-of net-spec vars h))

      ;; z = net(x + y + z), n times; then y = net(y + z).  The sums
      ;; follow the reference order: the injection y + x is added to z.
      ;; The third value lists the n latent states, newest first.
      (define (latent-recursion* vars x y z)
        (let loop ((i 0) (z z) (history '()))
          (if (< i n)
              (let ((z (net vars (add z (add y x)))))
                (loop (+ i 1) z (cons z history)))
              (values (net vars (add y z)) z history))))

      (define (latent-recursion vars x y z)
        (let-values (((y z history) (latent-recursion* vars x y z)))
          (values y z)))

      (define (output-logits vars y)
        (output-of lm-head vars y))

      ;; The halting head reads position 0 of each problem: the first
      ;; row of y (L, D), or the first D columns of y seen as (B, L D).
      (define (halt-logit vars y)
        (let ((shape (tensor-shape y)))
          (if (= (length shape) 2)
              (output-of q-head vars (reshape (slice-tensor y 0 1) (list D)))
              (let ((B (car shape)))
                (reshape (output-of q-head vars
                                    (slice-columns (reshape y (list B (* L D))) 0 D))
                         (list B))))))

      ;; T - 1 latent recursions on detached variables and inputs, then
      ;; one on VARS.  Frozen variables alone would still let a graph
      ;; grow through x, y or z, so these are detached as well.  With
      ;; T = 1 the live recursion starts from the given y and z.
      (define (deep-recursion/history vars x y z)
        (let ((frozen (vars-map detach vars))
              (x-detached (detach x)))
          (let loop ((t 1) (y y) (z z))
            (if (< t T)
                (let-values (((y z) (latent-recursion frozen x-detached
                                                      (detach y) (detach z))))
                  (loop (+ t 1) y z))
                (let-values (((y z history) (latent-recursion* vars x y z)))
                  (values (detach y) (detach z)
                          (output-logits vars y)
                          (halt-logit vars y)
                          (reverse history)))))))

      (define (deep-recursion vars x y z)
        (let-values (((y z logits halt history) (deep-recursion/history vars x y z)))
          (values y z logits halt)))

      (define (check-tokens tokens)
        (let ((shape (cond ((tensor? tokens) (tensor-shape tokens))
                           ((and (pair? tokens) (list? (car tokens)))
                            (list (length tokens) (length (car tokens))))
                           (else (list (length tokens))))))
          (unless (and (<= 1 (length shape) 2)
                       (= (last shape) L)
                       (or (not (and (pair? tokens) (list? (car tokens))))
                           (every (lambda (row) (= (length row) L)) tokens)))
            (error 'trm-embed "expected one token per position, for each problem" L shape))))

      (object
       ((trm? self) #t)
       ((trm-config self) config)
       ((trm-vars self) live-vars)
       ((trm-network-spec self) net-spec)

       ((parameters self) (tree-leaves (vars-params live-vars)))
       ((zero-grad-layer! self) (for-each zero-grad! (tree-leaves (vars-params live-vars))))

       ((trm-embed self tokens #!key (vars live-vars))
        (check-tokens tokens)
        (output-of embedding vars tokens))

       ((trm-initial-state self #!key (vars live-vars) (batch-size #f))
        (let* ((state (vars-state vars))
               (shape (if batch-size (list batch-size L D) (list L D)))
               (initial (lambda (name)
                          (reshape (repeat-rows (tree-ref state (list name))
                                                (* (or batch-size 1) L))
                                   shape))))
          (values (initial 'y-init) (initial 'z-init))))

       ((trm-latent-recursion self x y z #!key (vars live-vars))
        (latent-recursion vars x y z))

       ((trm-deep-recursion self x y z #!key (vars live-vars))
        (deep-recursion vars x y z))

       ((trm-deep-recursion/history self x y z #!key (vars live-vars))
        (deep-recursion/history vars x y z))

       ((trm-output-logits self y #!key (vars live-vars))
        (output-logits vars y))

       ((trm-halt-logit self y #!key (vars live-vars))
        (halt-logit vars y)))))

) ;; end module

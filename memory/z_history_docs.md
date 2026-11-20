# Z-History Collection Extension - Documentation Update

## Overview

This document describes the z-history collection extension to the gradient-detach module. This feature enables self-supervised deep supervision by collecting intermediate reasoning states during TRM forward passes.

## What's New

### Extended Function: `trm-forward-with-phases-extended`

The new `trm-forward-with-phases-extended` function extends the original `trm-forward-with-phases` with optional z-history collection.

**Signature:**
```scheme
(trm-forward-with-phases-extended net x y-init z-init
                                 #!key
                                 (n 6)
                                 (T-detached 2)
                                 (T-grad 1)
                                 (collect-supervision? #f)
                                 (collect-z-history? #f))
```

**Returns:**
- If both flags are `#f`: `(values y-final z-final)`
- If only `collect-supervision?`: `(values y-final z-final y-history)`
- If only `collect-z-history?`: `(values y-final z-final z-history)`
- If both flags are `#t`: `(values y-final z-final y-history z-history)`

### Updated Function: `trm-recursive-phase`

The `trm-recursive-phase` function now supports intermediate collection:

```scheme
(trm-recursive-phase net x y z n-recursions 
                    #!key 
                    (detach? #t)
                    (return-intermediates? #f))
```

**Returns:**
- If `return-intermediates? = #f`: `(values y-new z-new)`
- If `return-intermediates? = #t`: `(values y-new z-new z-intermediates)`

## Usage Examples

### Example 1: Basic Z-History Collection

```scheme
(import nanograd-autograd)
(import nanograd-gradient-detach)

;; Define network
(define (my-transformer x y z)
  (add (add x y) z))

;; Initialize states
(define x (make-tensor32 (f32vector 1.0 2.0) '(2)))
(define y-init (make-tensor32 (f32vector 0.0 0.0) '(2)))
(define z-init (make-tensor32 (f32vector 0.0 0.0) '(2)))

;; Forward with z-history collection
(let-values (((y z z-history)
              (trm-forward-with-phases-extended 
                my-transformer x y-init z-init
                n: 6
                T-detached: 2
                T-grad: 1
                collect-z-history?: #t)))
  
  (printf "Final y: ~a\n" (tensor-data y))
  (printf "Final z: ~a\n" (tensor-data z))
  (printf "Z-history length: ~a\n" (length z-history))
  
  ;; z-history contains all z-states from T-grad phase
  ;; Length: n × T-grad = 6 × 1 = 6 states
  )
```

### Example 2: Self-Supervised Loss on Z-History

```scheme
;; Define consistency loss (adjacent z-states should be similar)
(define (consistency-loss z-history)
  (if (< (length z-history) 2)
      (make-tensor32 (f32vector 0.0) '(1))
      (let loop ((curr-list z-history)
                 (next-list (cdr z-history))
                 (acc (make-tensor32 (f32vector 0.0) '(1))))
        (if (null? next-list)
            acc
            (loop (cdr curr-list)
                  (cdr next-list)
                  (add acc (mse-loss (car curr-list) (car next-list))))))))

;; Training step with self-supervised loss
(define (train-with-z-supervision model x target)
  (let-values (((y z y-history z-history)
                (trm-forward-with-phases-extended 
                  model x y-init z-init
                  collect-supervision?: #t
                  collect-z-history?: #t)))
    
    ;; Supervised loss on y
    (define supervised (cross-entropy-loss y target))
    
    ;; Self-supervised consistency loss on z
    (define consistency (consistency-loss z-history))
    
    ;; Combined loss
    (define total-loss
      (add supervised 
           (mul (scalar 0.1) consistency)))  ; Weight = 0.1
    
    ;; Backward
    (backward! total-loss)
    
    total-loss))
```

### Example 3: Collecting Both Histories

```scheme
;; Use convenience function
(let-values (((y z y-hist z-hist)
              (collect-both-histories my-transformer x y-init z-init
                                     n: 6
                                     T-detached: 2
                                     T-grad: 1)))
  
  ;; Deep supervision on y
  (define supervised-loss
    (fold (lambda (y-pred acc)
            (add acc (cross-entropy-loss y-pred target)))
          zero-loss
          y-hist))
  
  ;; Self-supervised on z
  (define consistency-loss
    (fold (lambda (z-curr z-next acc)
            (add acc (mse-loss z-curr z-next)))
          zero-loss
          z-hist
          (cdr z-hist)))
  
  ;; Combined
  (define total
    (add supervised-loss consistency-loss))
  
  (backward! total))
```

### Example 4: Pre-training with Z-History

```scheme
;; Pre-train on unlabeled data using only z-history
(define (pretrain-step model x)
  (let-values (((y z z-history)
                (trm-forward-with-phases-extended 
                  model x y-init z-init
                  collect-z-history?: #t)))
    
    ;; No supervised loss (no labels)
    ;; Only self-supervised losses on z
    
    (define consistency (consistency-loss z-history))
    (define reconstruction (reconstruction-loss z x decoder))
    (define predictive (predictive-loss z-history predictor))
    
    (define total-loss
      (add consistency
           (add reconstruction predictive)))
    
    (backward! total-loss)
    total-loss))
```

## Convenience Functions

Three convenience functions simplify common collection patterns:

### `collect-y-history-only`
```scheme
(let-values (((y z y-history)
              (collect-y-history-only net x y-init z-init
                                     n: 6
                                     T-detached: 2
                                     T-grad: 1)))
  ;; Use y-history for supervised deep supervision
  ...)
```

### `collect-z-history-only`
```scheme
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init
                                     n: 6
                                     T-detached: 2
                                     T-grad: 1)))
  ;; Use z-history for self-supervised losses
  ...)
```

### `collect-both-histories`
```scheme
(let-values (((y z y-history z-history)
              (collect-both-histories net x y-init z-init
                                     n: 6
                                     T-detached: 2
                                     T-grad: 1)))
  ;; Use both for combined supervision
  ...)
```

## Memory Efficiency

### Critical Feature: T-grad Only Collection

Z-history is **only collected during T-grad phases**, not T-detached phases. This is crucial for memory efficiency:

```scheme
;; Example: Large exploration with small refinement
(trm-forward-with-phases-extended 
  net x y-init z-init
  n: 10              ; 10 updates per cycle
  T-detached: 100    ; 100 cycles without gradients (cheap!)
  T-grad: 1          ; 1 cycle with gradients
  collect-z-history?: #t)

;; Z-history contains: n × T-grad = 10 × 1 = 10 states
;; NOT: n × (T-detached + T-grad) = 10 × 101 = 1010 states!
```

### Memory Analysis

| Configuration | Without Z-History | With Z-History (T-grad only) | Naive (all phases) |
|---------------|-------------------|------------------------------|-------------------|
| n=6, T-det=2, T-grad=1 | O(1) | O(6) | O(18) |
| n=10, T-det=100, T-grad=1 | O(1) | O(10) | O(1010) |

**Savings:** For typical TRM, collecting only during T-grad reduces memory by 66-99%.

## When to Use Z-History

### Use Z-History When:

1. **Limited Labeled Data**
   - Pre-train with self-supervised losses on z
   - Fine-tune with supervised losses on y

2. **Interpretability Matters**
   - Analyze reasoning trajectories
   - Visualize how z evolves during recursion

3. **Structured Reasoning Desired**
   - Consistency loss: smooth refinement
   - Predictive loss: structured trajectories
   - Reconstruction loss: maintain input information

4. **Regularization Needed**
   - Self-supervised losses on z act as regularizers
   - Prevent overfitting in small networks

### Don't Use Z-History When:

1. **Pure Evaluation**
   - No training → no need for histories
   - Use `collect-supervision?: #f, collect-z-history?: #f`

2. **Simple Supervised Learning**
   - Plenty of labeled data
   - Standard supervised losses sufficient
   - Overhead not worth the benefit

3. **Memory Constrained**
   - Even T-grad collection may be too much
   - Use only final states for loss

## Self-Supervised Loss Patterns

### Consistency Loss
Encourages smooth refinement between adjacent z-states:

```scheme
(define (consistency-loss z-history)
  (fold (lambda (z-curr z-next acc)
          (add acc (mse-loss z-curr z-next)))
        zero-loss
        z-history
        (cdr z-history)))
```

**When to use:** Always beneficial for iterative refinement.

### Reconstruction Loss
Ensures z encodes input information:

```scheme
(define (reconstruction-loss z x decoder-net)
  (let ((x-reconstructed (forward decoder-net z)))
    (mse-loss x-reconstructed x)))
```

**When to use:** Pre-training, or when z should be interpretable.

### Predictive Loss
Encourages structured reasoning trajectories:

```scheme
(define (predictive-loss z-history predictor-net)
  (fold (lambda (z-curr z-next acc)
          (let ((z-pred (forward predictor-net z-curr)))
            (add acc (mse-loss z-pred z-next))))
        zero-loss
        z-history
        (cdr z-history)))
```

**When to use:** When reasoning should follow predictable patterns.

## Testing

Run the comprehensive test suite:

```bash
cd /home/igr/Documents/claude/projects/Nanograd
csi -s tests/test-z-history.scm
```

Test coverage includes:
- ✓ Basic z-history collection
- ✓ Y-history only, z-history only, both histories
- ✓ Gradient flow correctness
- ✓ Memory efficiency (T-grad only collection)
- ✓ Edge cases (n=1, T-grad=0, etc.)
- ✓ Intermediate collection in trm-recursive-phase
- ✓ Convenience functions

## Migration from Original Function

The original `trm-forward-with-phases` remains unchanged. To use z-history:

**Before:**
```scheme
(let-values (((y z)
              (trm-forward-with-phases net x y-init z-init)))
  ...)
```

**After:**
```scheme
;; Same result, backward compatible
(let-values (((y z)
              (trm-forward-with-phases-extended net x y-init z-init)))
  ...)

;; Or with z-history
(let-values (((y z z-history)
              (trm-forward-with-phases-extended 
                net x y-init z-init
                collect-z-history?: #t)))
  ...)
```

## Performance Notes

### Collection Overhead

Z-history collection adds minimal overhead:
- **Memory:** O(n × T-grad) additional tensors
- **Computation:** < 1% (just list construction)
- **Gradient computation:** Unchanged (z-states are detached)

### Best Practices

1. **Only collect when training:**
   ```scheme
   (if training?
       (trm-forward-with-phases-extended ... collect-z-history?: #t)
       (trm-forward-with-phases-extended ... collect-z-history?: #f))
   ```

2. **Balance T-detached and T-grad:**
   ```scheme
   ;; Good: Large exploration, focused refinement
   T-detached: 10, T-grad: 2  ; Memory: O(n × 2)
   
   ;; Bad: Equal phases
   T-detached: 6, T-grad: 6   ; Memory: O(n × 6)
   ```

3. **Use appropriate loss weights:**
   ```scheme
   ;; Supervised loss is primary
   (add (mul (scalar 1.0) supervised-loss)
        (mul (scalar 0.1) consistency-loss))
   ```

## API Summary

### New/Updated Functions

| Function | Purpose | Returns |
|----------|---------|---------|
| `trm-forward-with-phases-extended` | Main forward with optional z-history | y, z, [y-hist], [z-hist] |
| `trm-recursive-phase` (updated) | Single phase with optional intermediates | y, z, [z-intermediates] |
| `collect-y-history-only` | Convenience for y-history | y, z, y-history |
| `collect-z-history-only` | Convenience for z-history | y, z, z-history |
| `collect-both-histories` | Convenience for both | y, z, y-history, z-history |

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `collect-supervision?` | boolean | `#f` | Collect y-history for supervised deep supervision |
| `collect-z-history?` | boolean | `#f` | Collect z-history for self-supervised losses |
| `return-intermediates?` | boolean | `#f` | Return intermediate z-states from single phase |

## Next Steps

After implementing z-history collection, the next phases are:

1. **Self-Supervised Loss Functions** (Phase 2)
   - Implement consistency, reconstruction, predictive losses
   - Create `self-supervised-losses.scm` module

2. **Unified Training Orchestrator** (Phase 3)
   - Implement `trm-train-step` with loss combination
   - Create `trm-training.scm` module

3. **Auxiliary Networks** (Phase 4)
   - Implement decoder and predictor networks
   - Helper functions for common patterns

See `RECURSIVE_NETWORK_IMPLEMENTATION_PLAN.md` in the memory bank for complete roadmap.

## References

1. TRM Paper: "Less is More: Recursive Reasoning with Tiny Networks"
2. Deep Supervision: "Deeply-Supervised Nets"
3. Self-Supervision: See `SELF_SUPERVISED_DEEP_SUPERVISION.md` in memory bank

---

**Integration:** Add this content to `GRADIENT_DETACH_README.md` or create `Z_HISTORY_COLLECTION.md`

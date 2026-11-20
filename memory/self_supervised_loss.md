# Self-Supervised Losses for Nanograd

## Overview

This module provides self-supervised loss functions that operate on reasoning states (z) to structure and constrain the recursive reasoning process in models like TRM. These losses derive training signal from data structure itself, not from external labels.

## Philosophy

**Self-Supervised ≠ Unsupervised**

Self-supervised learning uses the data itself to create supervision signals:
- Predict masked tokens (BERT)
- Predict next frame (video)
- Maximize agreement between augmentations (SimCLR)
- **For TRM: Structure the reasoning trajectory through z-states**

## Installation

```scheme
(import nanograd-autograd)
(import nanograd-gradient-detach)
(import nanograd-self-supervised-losses)
```

## Core Loss Functions

### 1. Consistency Loss

**Most Important - Use This First**

```scheme
(consistency-loss z-history #!key (distance-fn mse-loss))
```

**What it does:** Penalizes large changes between adjacent z-states. Encourages smooth, incremental refinement.

**Intuition:** Each reasoning step should make small, meaningful changes. Large jumps suggest unstable reasoning.

**Mathematical Form:**
```
L_consistency = Σ ||z_{i+1} - z_i||^2
```

**When to use:** 
- ✓ Always beneficial for iterative refinement
- ✓ First loss to try when adding self-supervision
- ✓ Works without any auxiliary networks

**Example:**
```scheme
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init)))
  
  ;; Simple consistency loss
  (define loss (consistency-loss z-history))
  
  (backward! loss))
```

**Typical weight:** λ = 0.1 to 1.0

---

### 2. Reconstruction Loss

```scheme
(reconstruction-loss z x decoder-net #!key (loss-fn mse-loss))
```

**What it does:** Ensures z encodes enough information to reconstruct the input x.

**Intuition:** If z contains useful reasoning, it should retain problem context. Prevents z from "forgetting" the input during recursion.

**Mathematical Form:**
```
L_reconstruction = ||decoder(z) - x||^2
```

**When to use:**
- ✓ Pre-training on unlabeled data
- ✓ When z should be interpretable
- ✓ Multi-task learning (z is shared representation)

**Requires:** Decoder network `z -> x`

**Example:**
```scheme
;; Create decoder (MLP: z -> x)
(define decoder (make-sequential
  (list
    (make-dense z-dim 128)
    (make-relu)
    (make-dense 128 x-dim))))

;; Reconstruction loss
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init)))
  
  (define loss (reconstruction-loss z x decoder))
  (backward! loss))
```

**Typical weight:** λ = 0.05 to 0.5

---

### 3. Predictive Coding Loss

```scheme
(predictive-loss z-history predictor-net #!key (loss-fn mse-loss))
```

**What it does:** Encourages each z-state to predict the next z-state. Structured reasoning trajectory.

**Intuition:** If reasoning is purposeful, each step should be somewhat predictable from the previous. Prevents random changes.

**Mathematical Form:**
```
L_predictive = Σ ||predictor(z_i) - z_{i+1}||^2
```

**When to use:**
- ✓ When reasoning should follow predictable patterns
- ✓ Sequential decision-making tasks
- ✓ When you want interpretable reasoning progression

**Requires:** Predictor network `z_t -> z_{t+1}`

**Example:**
```scheme
;; Create predictor (MLP: z -> z)
(define predictor (make-sequential
  (list
    (make-dense z-dim 64)
    (make-relu)
    (make-dense 64 z-dim))))

;; Predictive loss
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init)))
  
  (define loss (predictive-loss z-history predictor))
  (backward! loss))
```

**Typical weight:** λ = 0.05 to 0.5

---

### 4. Contrastive Loss

```scheme
(contrastive-z-loss z-correct z-incorrect margin #!key (use-squared? #t))
```

**What it does:** Encourages different reasoning patterns for correct vs incorrect predictions.

**Intuition:** The model should develop distinct strategies for different problem types, not collapse to a single pattern.

**Mathematical Form:**
```
L_contrastive = max(0, margin - ||z_correct - z_incorrect||)^2
```

**When to use:**
- ✓ Classification or decision tasks
- ✓ When you have multiple examples per batch
- ✓ Preventing collapse to single attractor

**Requires:** Pairs of (correct, incorrect) z-states

**Example:**
```scheme
;; Get z-states for correct and incorrect predictions
(let-values (((y-correct z-correct _)
              (trm-forward-with-phases-extended net x-correct ...)))
  
  (let-values (((y-incorrect z-incorrect _)
                (trm-forward-with-phases-extended net x-incorrect ...)))
    
    ;; Contrastive loss (margin = 1.0)
    (define loss (contrastive-z-loss z-correct z-incorrect 1.0))
    (backward! loss)))
```

**Typical weight:** λ = 0.1 to 1.0, margin = 0.5 to 2.0

---

### 5. Information Bottleneck Loss

```scheme
(information-bottleneck-loss z beta #!key (use-variance? #t))
```

**What it does:** Encourages z to be compact (low entropy). Forces efficient use of reasoning state.

**Intuition:** Store only task-relevant information in z. Like an attention mechanism for the reasoning state.

**Mathematical Form:**
```
L_bottleneck = β × variance(z)  or  β × ||z||^2
```

**When to use:**
- ✓ Preventing overfitting (regularization)
- ✓ Learning compact representations
- ✓ Transfer learning (encourage general features)

**Example:**
```scheme
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init)))
  
  ;; Bottleneck with β = 0.05
  (define loss (information-bottleneck-loss z 0.05))
  (backward! loss))
```

**Typical weight:** β = 0.01 to 0.1

---

### 6. Diversity Loss

```scheme
(diversity-loss z-history #!key (min-distance 0.1))
```

**What it does:** Encourages diverse z-states across the trajectory. Prevents collapse to single attractor.

**Intuition:** If all z-states are identical, the model isn't exploring the reasoning space. Maintain diversity while solving task.

**Mathematical Form:**
```
L_diversity = Σ_{i<j} max(0, min_distance - ||z_i - z_j||)
```

**When to use:**
- ⚠ Carefully - can conflict with consistency loss
- ✓ When reasoning should explore multiple hypotheses
- ✓ Beam search-like reasoning

**Example:**
```scheme
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init)))
  
  ;; Encourage min distance of 0.2 between states
  (define loss (diversity-loss z-history min-distance: 0.2))
  (backward! loss))
```

**Typical weight:** λ = 0.01 to 0.1 (use sparingly)

---

### 7. Smoothness Loss

```scheme
(smoothness-loss z-history)
```

**What it does:** Penalizes large second derivatives. Encourages smooth changes in rate of change.

**Intuition:** Not only should adjacent states be similar, but the rate of change should also be smooth. Prevents oscillations.

**Mathematical Form:**
```
L_smoothness = Σ ||z_{i+1} - 2z_i + z_{i-1}||^2  (second derivative)
```

**When to use:**
- ✓ When consistency loss alone insufficient
- ✓ Preventing zig-zagging in reasoning space
- ✓ Complementary to consistency loss

**Example:**
```scheme
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init)))
  
  (define loss (smoothness-loss z-history))
  (backward! loss))
```

**Typical weight:** λ = 0.05 to 0.2

---

## Combined Loss Function

### Convenience Function: All Losses in One

```scheme
(combined-self-supervised-loss z-history z-final x
  #!key
  (decoder-net #f)
  (predictor-net #f)
  (lambda-consistency 1.0)
  (lambda-reconstruction 0.0)
  (lambda-predictive 0.0)
  (lambda-bottleneck 0.0)
  (lambda-diversity 0.0)
  (lambda-smoothness 0.0))
```

**Returns:** `(values total-loss loss-components)`

**Example:**
```scheme
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init)))
  
  (let-values (((loss components)
                (combined-self-supervised-loss z-history z x
                  decoder-net: decoder
                  predictor-net: predictor
                  lambda-consistency: 1.0
                  lambda-reconstruction: 0.5
                  lambda-predictive: 0.3)))
    
    ;; Backward
    (backward! loss)
    
    ;; Display breakdown
    (printf "Total: ~a\n" (tensor-ref loss 0))
    (printf "Consistency: ~a\n" 
            (tensor-ref (cdr (assoc 'consistency components)) 0))))
```

---

## Usage Patterns

### Pattern 1: Start Simple - Consistency Only

**Recommended First Step**

```scheme
(let-values (((y z z-history)
              (collect-z-history-only net x y-init z-init
                                     n: 6
                                     T-detached: 2
                                     T-grad: 1)))
  
  ;; Just consistency
  (define loss-self (consistency-loss z-history))
  
  ;; Combined with supervised
  (define loss-supervised (cross-entropy-loss y target))
  (define total (add loss-supervised
                    (mul (scalar 0.1) loss-self)))
  
  (backward! total))
```

**Benefits:** No auxiliary networks needed, always helpful, easy to tune.

---

### Pattern 2: Pre-training (Unsupervised)

**Use when you have unlabeled data**

```scheme
;; Pre-train on unlabeled data
(define (pretrain-step model x)
  (let-values (((y z z-history)
                (collect-z-history-only model x y-init z-init)))
    
    ;; No supervised loss (no labels!)
    ;; Only self-supervised objectives
    (let-values (((loss components)
                  (combined-self-supervised-loss z-history z x
                    decoder-net: decoder
                    predictor-net: predictor
                    lambda-consistency: 1.0
                    lambda-reconstruction: 0.5
                    lambda-predictive: 0.5)))
      
      (backward! loss)
      loss)))

;; Then fine-tune on labeled data
(define (finetune-step model x target)
  (let-values (((y z z-history)
                (collect-z-history-only model x y-init z-init)))
    
    ;; Supervised is primary
    (define loss-supervised (cross-entropy-loss y target))
    (define loss-consistency (mul (scalar 0.1) 
                                 (consistency-loss z-history)))
    
    (define total (add loss-supervised loss-consistency))
    (backward! total)
    total))
```

---

### Pattern 3: Mixed Supervision

**Combine supervised (y) + self-supervised (z)**

```scheme
(let-values (((y z y-history z-history)
              (collect-both-histories net x y-init z-init)))
  
  ;; Supervised deep supervision on y
  (define loss-supervised
    (fold (lambda (y-pred acc)
            (add acc (cross-entropy-loss y-pred target)))
          zero-loss
          y-history))
  
  ;; Self-supervised on z
  (define loss-consistency (consistency-loss z-history))
  (define loss-reconstruction (reconstruction-loss z x decoder))
  
  ;; Combined
  (define total
    (add (mul (scalar 1.0) loss-supervised)
         (add (mul (scalar 0.1) loss-consistency)
              (mul (scalar 0.05) loss-reconstruction))))
  
  (backward! total))
```

---

### Pattern 4: Contrastive Learning

**Different reasoning for different problems**

```scheme
;; Process batch of examples
(define z-corrects '())
(define z-incorrects '())

(for-each
  (lambda (x target)
    (let-values (((y z _)
                  (trm-forward-with-phases-extended net x y-init z-init)))
      
      (if (correct-prediction? y target)
          (set! z-corrects (cons z z-corrects))
          (set! z-incorrects (cons z z-incorrects)))))
  x-batch target-batch)

;; Contrastive loss on collected z-states
(define loss
  (fold (lambda (z-c z-i acc)
          (add acc (contrastive-z-loss z-c z-i 1.0)))
        zero-loss
        z-corrects
        z-incorrects))

(backward! loss)
```

---

## Loss Weight Guidelines

### Recommended Starting Points

| Loss | Weight (λ) | Notes |
|------|-----------|-------|
| Supervised | 1.0 | Primary objective |
| Consistency | 0.1 - 1.0 | Start with 0.1 |
| Reconstruction | 0.05 - 0.5 | Requires decoder |
| Predictive | 0.05 - 0.5 | Requires predictor |
| Bottleneck | 0.01 - 0.1 | β in formula |
| Diversity | 0.01 - 0.1 | Use sparingly |
| Smoothness | 0.05 - 0.2 | Complementary to consistency |

### Tuning Strategy

1. **Start with supervised only** - Get baseline
2. **Add consistency (λ=0.1)** - Should improve immediately
3. **Increase consistency weight** - Try 0.2, 0.5, 1.0
4. **Add reconstruction** - If interpretability matters
5. **Add predictive** - If structure matters
6. **Add others carefully** - May not always help

### Red Flags

⚠ **Weights too high** if:
- Training becomes unstable
- Supervised loss stops decreasing
- Self-supervised losses dominate

⚠ **Weights too low** if:
- No improvement over baseline
- Self-supervised losses near zero

---

## Auxiliary Networks

### Decoder Network

Maps z -> x for reconstruction loss:

```scheme
(define (make-decoder z-dim x-dim)
  (make-sequential
    (list
      (make-dense z-dim 256)
      (make-relu)
      (make-dense 256 128)
      (make-relu)
      (make-dense 128 x-dim))
    name: "Decoder"))
```

**Design tips:**
- Keep it small (1-3 layers)
- Mirror the encoder structure
- Don't overpower main objective

### Predictor Network

Maps z_t -> z_{t+1} for predictive loss:

```scheme
(define (make-predictor z-dim)
  (make-sequential
    (list
      (make-dense z-dim 128)
      (make-relu)
      (make-dense 128 z-dim))
    name: "Predictor"))
```

**Design tips:**
- Can be shallow (1-2 layers)
- Residual connection helpful: z_{t+1} = z_t + predictor(z_t)
- Train jointly with main model

---

## Complete Training Example

```scheme
;; Setup
(define trm-model (make-trm-network d-model: 256))
(define decoder (make-decoder z-dim: 256 x-dim: 784))
(define predictor (make-predictor z-dim: 256))
(define optimizer (make-adam (model-parameters trm-model) lr: 1e-4))

;; Training step
(define (train-step x target)
  (let-values (((y z y-history z-history)
                (collect-both-histories trm-model x y-init z-init
                                       n: 6
                                       T-detached: 2
                                       T-grad: 1)))
    
    ;; Supervised loss on y (deep supervision)
    (define loss-supervised
      (fold (lambda (y-pred acc)
              (add acc (cross-entropy-loss y-pred target)))
            (make-tensor32 (f32vector 0.0) '(1))
            y-history))
    
    ;; Self-supervised losses on z
    (let-values (((loss-self components)
                  (combined-self-supervised-loss z-history z x
                    decoder-net: decoder
                    predictor-net: predictor
                    lambda-consistency: 1.0
                    lambda-reconstruction: 0.5
                    lambda-predictive: 0.3)))
      
      ;; Combined
      (define total (add loss-supervised loss-self))
      
      ;; Backward and optimize
      (backward! total)
      (optimizer-step! optimizer)
      
      ;; Return losses for logging
      (values (tensor-ref total 0)
              (tensor-ref loss-supervised 0)
              (tensor-ref loss-self 0)
              components))))

;; Training loop
(for-each
  (lambda (epoch)
    (for-each
      (lambda (x target)
        (let-values (((total sup self components) (train-step x target)))
          (when (= (modulo epoch 10) 0)
            (printf "Epoch ~a: Total=~a, Sup=~a, Self=~a\n"
                    epoch total sup self))))
      x-batch target-batch))
  (iota 100))
```

---

## Common Issues and Solutions

### Issue 1: Loss Explodes

**Symptoms:** Loss becomes NaN or infinity

**Solutions:**
- ✓ Reduce self-supervised loss weights
- ✓ Check gradient clipping
- ✓ Verify network outputs are bounded
- ✓ Use squared hinge instead of linear

### Issue 2: No Improvement

**Symptoms:** Self-supervised losses don't help

**Solutions:**
- ✓ Increase consistency weight (try 0.5, 1.0)
- ✓ Verify z-history is being collected
- ✓ Check auxiliary networks are training
- ✓ Try different loss combinations

### Issue 3: Conflicting Losses

**Symptoms:** Some losses decrease, others increase

**Solutions:**
- ✓ Don't use diversity + consistency together
- ✓ Reduce conflicting loss weights
- ✓ Focus on 1-2 complementary losses
- ✓ Monitor loss component trends

### Issue 4: Slow Training

**Symptoms:** Training takes much longer

**Solutions:**
- ✓ Reduce number of self-supervised losses
- ✓ Make auxiliary networks smaller
- ✓ Use lower T-grad for z-collection
- ✓ Profile to find bottleneck

---

## Testing

Run the test suite:

```bash
cd /home/igr/Documents/claude/projects/Nanograd
csi -s tests/test-self-supervised-losses.scm
```

**Test coverage:**
- ✓ All 7 loss functions
- ✓ Combined loss function
- ✓ Gradient flow
- ✓ Edge cases
- ✓ Numerical correctness (40+ tests)

---

## Next Steps

After implementing self-supervised losses:

**Phase 3: Training Integration**
- Create `trm-training.scm` module
- Implement `trm-train-step` with unified interface
- Handle batch processing
- Add logging and monitoring

See `RECURSIVE_NETWORK_IMPLEMENTATION_PLAN.md` for complete roadmap.

---

## References

1. **BERT Pre-training:** Devlin et al., "Pre-training of Deep Bidirectional Transformers"
2. **SimCLR:** Chen et al., "A Simple Framework for Contrastive Learning"
3. **Predictive Coding:** Rao & Ballard, "Predictive Coding in the Visual Cortex"
4. **Information Bottleneck:** Tishby et al., "The Information Bottleneck Method"
5. **Deep Supervision:** Lee et al., "Deeply-Supervised Nets"
6. **TRM Paper:** Jolicoeur-Martineau, "Less is More: Recursive Reasoning with Tiny Networks"

---

## Summary

Self-supervised losses structure recursive reasoning by:

1. **Consistency** - Smooth refinement (start here!)
2. **Reconstruction** - Preserve input information
3. **Predictive** - Structured trajectories
4. **Contrastive** - Distinct patterns per problem
5. **Bottleneck** - Efficient encoding
6. **Diversity** - Explore reasoning space
7. **Smoothness** - Prevent oscillations

**Best practice:** Start with consistency loss (λ=0.1), add others gradually based on your task.

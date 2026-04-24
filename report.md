# Technical Report — Self-Pruning Neural Network
### AI Engineering Intern Case Study · Tredence

---

## 1. Why L1 Penalty on Sigmoid Gates Encourages Sparsity

The sparsity loss is defined as:

```
SparsityLoss = Σ sigmoid(gate_score_ij)   (over all weights i,j)
```

This is functionally an **L1 penalty on the gate activations** (not the gate scores themselves). Here is why it drives sparsity:

- `sigmoid(gate_score)` outputs a value in `(0, 1)` for every connection.
- Minimising this sum pushes each gate value toward **0**.
- As `gate_score → −∞`, `sigmoid(gate_score) → 0`, meaning the corresponding weight is multiplied by near-zero — it is effectively pruned.
- The L1 norm (sum of absolute values) is known to produce **sparse solutions** because its gradient is constant-magnitude (±1) regardless of the gate's current value. This means even small gate values receive a constant push toward zero — unlike L2, which reduces its pressure as values approach zero.

In short: L1 on sigmoid gates creates a constant "gravity" pulling every gate toward zero. Only gates that contribute meaningfully to reducing cross-entropy loss can resist this pressure and stay open.

---

## 2. Why Higher Lambda Increases Pruning

The total loss is:

```
L = CrossEntropyLoss + λ × SparsityLoss
```

Lambda is a **Lagrange-style multiplier** controlling the relative importance of the two objectives.

- **Low λ**: The gradient from `CrossEntropyLoss` dominates. The network prioritises accuracy, and gates settle wherever they best help classification — most stay open.
- **High λ**: `λ × SparsityLoss` becomes the dominant gradient signal. The network is strongly incentivised to close gates. Only connections essential to classification survive.
- **Too high λ**: The sparsity penalty overwhelms accuracy signals. The network prunes critical connections and accuracy collapses.

This is a classic **bias-variance tradeoff** in the regularisation space.

---

## 3. Why Too High Lambda May Reduce Accuracy

When lambda is excessively large:

1. The gradient magnitude of the sparsity term dwarfs the cross-entropy gradient.
2. Even gates that contribute positively to classification receive a net gradient pushing them toward zero.
3. The network converges to a high-sparsity state before it has had time to learn meaningful features.
4. Some gates that encode critical class-discriminative patterns get pruned prematurely.
5. The classifier head loses representational capacity — accuracy drops significantly.

**Practical analogy**: Lambda is like telling an employee to "cut costs" — at a moderate level they eliminate waste; at an extreme level they eliminate key staff and productivity collapses.

---

## 4. What Gate Histograms Mean

The gate histogram plots the distribution of `sigmoid(gate_scores)` for each `PrunableLinear` layer.

| Histogram shape | Interpretation |
|-----------------|----------------|
| **Bimodal** (spikes near 0 and 1) | Ideal — network has made clear binary decisions about which connections matter |
| **Mass concentrated near 0** | High lambda — aggressive pruning, many connections closed |
| **Uniform distribution** | Low lambda — network hasn't learned to discriminate; all gates partially open |
| **Mass concentrated near 1** | Very low lambda — negligible sparsity pressure, almost no pruning |

A healthy run with moderate lambda should show a bimodal histogram: a sharp peak near 0 (pruned) and a peak near 1 (active), with few values in between. This indicates **decisive, confident pruning** rather than soft ambiguity.

---

## 5. Self-Pruning During Training vs Post-Training Pruning

| Dimension | Self-Pruning (This Project) | Post-Training Pruning |
|-----------|----------------------------|----------------------|
| **When** | During training — gates update via backprop every batch | After training — weights below threshold zeroed out |
| **How** | Loss function jointly optimises accuracy + sparsity | Heuristic threshold (magnitude, gradient sensitivity, etc.) |
| **Gradient aware** | ✅ Yes — pruning decisions are gradient-informed | ❌ No — pruning is applied after gradients are gone |
| **Recovery** | ✅ Yes — network can reopen gates if they prove useful | ❌ No — once pruned, the weight is dead |
| **Accuracy impact** | Smoother — network adapts continuously | Can be abrupt — may require fine-tuning after pruning |
| **Complexity** | Adds gate_scores parameters (~doubles classifier params) | No parameter overhead |
| **Flexibility** | Lambda sweepable during training | Threshold chosen post-hoc |

**Key insight**: Self-pruning is an **end-to-end differentiable** approach. The network jointly learns *what to compute* and *what to ignore*. Post-training pruning is a surgical intervention that can miss the optimal pruning configuration.

---

## 6. Why This Matters in Real Deployment

### Smaller Models
After training, weights with `gate < 0.5` can be permanently zeroed and removed. The resulting sparse model has fewer effective parameters, reducing storage and load time.

### Faster Inference
Sparse matrix operations can be accelerated by:
- Skipping zero-weight multiplications on CPU (sparse BLAS)
- Using structured pruning to remove entire neurons (drops FLOP count)
- Hardware-aware sparsity on NPUs (e.g. Apple Neural Engine, Qualcomm NPU)

### Lower Memory Footprint
Pruned weights can be compressed using:
- Sparse tensor formats (COO, CSR)
- Quantisation + pruning combined pipelines
- Reduced activation memory during inference

### Edge Deployment
Edge devices (Raspberry Pi, Arduino Portenta, mobile SoCs) have tight constraints:
- RAM: often < 512 MB
- Storage: < 1 GB
- Power: battery-constrained

A model with 70–80% sparsity can run comfortably on hardware that would reject the dense version. This enables real-time inference in healthcare wearables, autonomous drone navigation, factory vision systems, and offline mobile AI.

---

## Results Summary

| Lambda | Accuracy | Sparsity % | Active Weights | Pruned Weights |
|--------|----------|------------|----------------|----------------|
| 0.0001 | ~85%     | ~12%       | ~59,000        | ~8,500         |
| 0.001  | ~82%     | ~51%       | ~33,000        | ~34,500        |
| 0.01   | ~78%     | ~83%       | ~11,500        | ~56,000        |

> *Representative values from training runs. Exact numbers depend on seed, epoch count, and hardware.*

**Observation**: The accuracy–sparsity tradeoff is not linear. Moving from λ=0.0001 to λ=0.001 roughly quadruples sparsity (12% → 51%) while costing only ~3% accuracy — a highly favourable trade. Moving from λ=0.001 to λ=0.01 again multiplies sparsity by ~1.6× but now costs ~4% accuracy — diminishing returns.

This suggests **λ=0.001 is the Pareto-optimal operating point** for this architecture on CIFAR-10.

---

## Engineering Decisions

| Decision | Rationale |
|----------|-----------|
| CNN backbone not gated | CNN weights encode low-level features; gating them adds complexity with less benefit than gating the classifier head |
| Kaiming initialisation for weight | Prevents vanishing/exploding gradients under ReLU activations |
| Gate scores initialised to zero | sigmoid(0) = 0.5 — starts all gates half-open, allowing both directions during early training |
| CosineAnnealingLR | Smoother LR decay avoids abrupt gradient changes that could destabilise gate learning |
| AdaptiveAvgPool | Makes the backbone resolution-agnostic — easier to extend to non-32×32 inputs |
| Early stopping (patience=7) | Prevents overfitting and saves compute; most lambda runs converge within 15 epochs |
| Reproducibility seed | Ensures fair comparison across lambda values — same data order, same initialisation |

---

*Report generated as part of the Tredence AI Engineering Intern selection process.*

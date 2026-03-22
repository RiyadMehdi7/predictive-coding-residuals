# Predictive Coding Residual Connections — Research Program

## Research Question
Does replacing standard transformer residual connections with prediction-error
residuals improve language modeling performance (val_bpb) in small GPT models?

## Background
In predictive coding (neuroscience), cortical layers predict the output of the
next layer, and only prediction ERRORS propagate upward. We test this in
transformers by modifying the skip connection from:
  y = x + f(x)
to:
  y = x + (f(x) - pred(x))
where pred(x) is a lightweight learned predictor, trained with an auxiliary
MSE loss on predicting block output from block input.

## Important: Existing Architecture Details
The model already has per-layer `resid_lambdas` and `x0_lambdas`. The GPT.forward does:
  x = resid_lambdas[i] * x + x0_lambdas[i] * x0
before each block call. The Block.forward does:
  x = x + self.attn(norm(x), ve, cos_sin, window_size)
  x = x + self.mlp(norm(x))

The PC modification goes INSIDE Block.forward, replacing the `+ self.attn(...)` and
`+ self.mlp(...)` additions with prediction-error versions.

Current model: DEPTH=8, n_embd=512 (aspect_ratio=64), ~50M params.
Full predictor overhead: 2 × 8 × 512² = ~4.2M extra params (~8% overhead).

## Experiment Protocol

### Phase 1: Establish Baseline (Experiment 1)
Run unmodified train.py. Record val_bpb as BASELINE.

### Phase 2: Core Hypothesis (Experiments 2-8)
Implement PredictiveCodingResidual module. Add it to Block.__init__ and Block.forward.
The module:
  - Has a linear predictor: pred(x) = W @ x
  - Computes error: error = block_output - pred(x)
  - Returns error (which replaces block_output in the residual addition)
  - Accumulates aux_loss = aux_weight * MSE(pred(x), block_output.detach())

Collect aux_loss from all blocks and add to the main CE loss in the training loop.

Test these configurations:
1. Full PC residuals (all blocks, attn+mlp), aux_weight=0.01
2. Full PC residuals, aux_weight=0.001
3. Full PC residuals, aux_weight=0.1
4. PC on attention only (not MLP), aux_weight=0.01
5. PC on MLP only (not attention), aux_weight=0.01
6. PC on first half of layers only (layers 0-3), aux_weight=0.01
7. PC on second half of layers only (layers 4-7), aux_weight=0.01

### Phase 3: Parameter Efficiency (Experiments 9-14)
The full predictor adds ~4.2M params. Test lighter versions:
8. Rank-reduced predictor (512->128->512), all blocks, aux_weight=best from Phase 2
9. Rank-reduced predictor (512->64->512), all blocks
10. Shared predictor across all layers (one for attn, one for MLP)
11. Scalar gate: y = x + sigmoid(alpha) * (f(x) - pred(x)), learned alpha per block
12. Best config from Phase 2 but with rank-reduced predictor (512->128->512)
13. "Fat baseline" control: add equivalent extra params to MLP width instead of PC predictors

### Phase 4: Variants (Experiments 15-21)
14. Gated error: y = x + sigmoid(||error||/dim) * f(x) — use error magnitude as gate
15. No detach: let aux loss gradients flow into the main model
16. Warmup: standard residuals for first 30% of training, then switch to PC
17. Decay aux_weight from 0.1 -> 0.001 over training (linear schedule)
18. Best config + log per-layer prediction accuracy at eval time
19. Best overall config with 2x aux_weight
20. Best overall config with 0.5x aux_weight

### Phase 5: Analysis (Experiments 22+)
21. Best config + comprehensive per-layer logging:
    - Mean |error| / |f(x)| ratio per layer (how much does prediction reduce?)
    - Prediction R-squared per layer (how predictable is each layer's output?)
    - Log these at each eval step
22. If any PC config beat baseline: run 3 seeds for error bars
23. Combine best PC config with any other beneficial modifications found

## Constraints
- Do NOT modify prepare.py
- Keep changes to train.py only
- Primary metric: val_bpb (lower = better)
- Secondary metric (log but don't optimize): peak_vram_mb
- If a config crashes, try reducing DEVICE_BATCH_SIZE before giving up
- If parameter overhead causes OOM, use rank-reduced predictor
- ALWAYS log the prediction error ratio per layer when possible

## What to Record in results.tsv
commit	val_bpb	memory_gb	status	description

## Important Notes
- The predictor adds parameters. If val_bpb improves, we MUST verify it's not
  just from having more parameters. The "fat baseline" (Exp 13) is critical.
- Even if val_bpb does NOT improve, the per-layer prediction accuracy analysis
  is valuable. Track how predictable each layer's transformation is.
- The existing resid_lambdas and x0_lambdas are important — don't break them.
  PC modifications go inside Block.forward, not in GPT.forward.
- Be careful with the optimizer: new PC predictor parameters need their own
  optimizer group. Use AdamW for them (they're linear layers, not 2D matrices
  that would benefit from Muon). Add them as a new param group with reasonable LR.
- Prefer SIMPLE implementations. 30 lines of clean code > 100 lines of clever code.

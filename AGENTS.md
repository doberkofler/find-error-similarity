# Agent Rules for find-error-similarity

This repository trains a small TensorFlow.js classifier on error text and
callstacks using TF-IDF features, then predicts categories for new errors.

## Commands

```bash
pnpm install
pnpm verify          # tsc, Oxlint, Knip, Oxfmt, Vitest coverage
pnpm typecheck
pnpm lint
pnpm format
pnpm format:check
pnpm knip
pnpm test
pnpm test:coverage
pnpm train
pnpm predict
```

`src/train.ts` and `src/predict.ts` are executed directly by Node.js 26 via
native TypeScript type stripping. The repository has no build step and no
generated artifacts.

## Invariants

- Training data is `data/traning_success.json`, newline-delimited JSON with
  `id`, `text`, `callstack`, and `category`. Records with an empty category are
  skipped. The existing filename spelling is intentional.
- `installTensorFlowNodeCompat()` must run before TensorFlow operations because
  `@tensorflow/tfjs-node` 4.22.0 still calls `util.isArray` and
  `util.isNullOrUndefined`, which Node.js removed.
- Node.js runs TypeScript directly: keep source syntax erasable (`erasableSyntaxOnly`).
- `@tensorflow/tfjs-node` 4.22.0 is the latest stable release and must not be
  downgraded to avoid the Node.js compatibility shim.
- Tests must not write to the repository data directory; use temporary
  directories and clean them up.
- Never commit `data`, `node_modules`, or `coverage`.

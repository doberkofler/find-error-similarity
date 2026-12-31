# Use TensorFlow to find similarities between errors

Trains a small TensorFlow.js classifier over error text and callstacks using
TF-IDF features, then predicts the category of matching errors.

## Requirements

- Node.js 26 or newer
- The latest stable pnpm release

## Install

```bash
pnpm install
```

`@tensorflow/tfjs-node` downloads its native N-API binding during install.
TypeScript files run directly with Node.js, so there is no build step.

## Data

Training records are newline-delimited JSON in `data/traning_success.json`
(the filename is part of the existing data contract). Each line must contain:

```json
{"id": 1, "text": "error message", "callstack": "stack trace", "category": "category name"}
```

Records with an empty `category` are skipped. The `data` directory is ignored by
Git.

## Run

```bash
pnpm train
pnpm predict
```

`train` saves the trained model in `data/`; `predict` reloads it and reports
prediction successes and failures over the training file.

## Development

```bash
pnpm install
pnpm verify
```

`pnpm verify` runs TypeScript type checking, Oxlint with type-aware checks, Knip,
Oxfmt formatting verification, and Vitest coverage.

Individual commands:

```bash
pnpm typecheck
pnpm lint
pnpm knip
pnpm format
pnpm format:check
pnpm test
pnpm test:coverage
```

## Compatibility notes

- `@tensorflow/tfjs-node` 4.22.0 is the latest stable release. It still calls
  the deprecated `util.isArray` and `util.isNullOrUndefined` helpers removed from
  Node.js. `src/tfNodeCompat.ts` restores those helpers before any TensorFlow
  operation runs.
- `ModelLoggingVerbosity` is not exported from the `@tensorflow/tfjs-layers`
  package root. The training options set the silent verbosity value through
  `Object.assign` with a short comment at the call site.

import {linter as defaults} from './oxc.config.ts';

// Project-specific Oxlint overrides.
const rules: Partial<typeof defaults.rules> = {};
type OverrideType = Readonly<{files: readonly string[]; rules: Readonly<Record<string, 'off' | 'warn' | 'error'>>}>;
const overrides: OverrideType[] = [];
const base: {readonly overrides?: readonly OverrideType[]} = defaults;
const defaultOverrides = base.overrides ?? [];

const config = {
	...defaults,
	rules: {...defaults.rules, ...rules},
	overrides: [...defaultOverrides, ...overrides],
};

export default config;

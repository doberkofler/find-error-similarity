import {defineConfig} from 'vitest/config';

export default defineConfig({
	test: {
		environment: 'node',
		include: ['test/**/*.test.ts'],
		reporters: ['default'],
		coverage: {
			provider: 'v8',
			include: ['src/**/*.ts'],
			exclude: ['src/train.ts', 'src/predict.ts'],
			reporter: ['text'],
			thresholds: {
				statements: 90,
				lines: 90,
				functions: 90,
				branches: 75,
			},
		},
	},
});

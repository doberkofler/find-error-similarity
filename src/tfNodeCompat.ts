/**
 * Node.js removed the deprecated `util.isArray` and `util.isNullOrUndefined`
 * helpers that `@tensorflow/tfjs-node` 4.22.0 still calls internally.
 */
export const installTensorFlowNodeCompat = (): void => {
	const nodeUtil = process.getBuiltinModule('node:util');

	Object.assign(nodeUtil, {
		isArray: Array.isArray,
		isNullOrUndefined: (value: unknown): boolean => value === null || value === undefined,
	});
};

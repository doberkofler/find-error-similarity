import * as fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {createModel} from '../src/model.ts';
import {loadModel, preprocessData, readTrainingRecords, saveModel, Spinner} from '../src/util.ts';

type SpinnerDoubleType = {
	text: string;
	render: ReturnType<typeof vi.fn<() => void>>;
	succeed: ReturnType<typeof vi.fn<(message?: string) => void>>;
	fail: ReturnType<typeof vi.fn<(message?: string) => void>>;
	start: ReturnType<typeof vi.fn<() => SpinnerDoubleType>>;
};

const doubles = vi.hoisted(() => ({
	ora: vi.fn<() => SpinnerDoubleType>(() => {
		const spinner: SpinnerDoubleType = {
			text: '',
			render: vi.fn<() => void>(),
			succeed: vi.fn<(message?: string) => void>(),
			fail: vi.fn<(message?: string) => void>(),
			start: vi.fn<() => SpinnerDoubleType>(),
		};
		spinner.start.mockReturnValue(spinner);
		return spinner;
	}),
}));

vi.mock(import('ora'), () => ({default: doubles.ora}) as never);

const temporaryDirectories: string[] = [];

const createTrainingFile = async (rows: readonly unknown[]): Promise<string> => {
	const directory = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'find-error-similarity-'));
	temporaryDirectories.push(directory);
	const filePath = path.join(directory, 'training.json');
	await fs.promises.writeFile(filePath, rows.map((row) => JSON.stringify(row)).join('\n'), 'utf8');
	return filePath;
};

const record = (id: number, category: string): Record<string, unknown> => ({
	id,
	text: `text ${id}`,
	callstack: `stack ${id}`,
	category,
});

const removeDirectory = async (directory: string): Promise<void> => {
	await fs.promises.rm(directory, {recursive: true, force: true});
};

const cleanTemporaryDirectories = async (): Promise<void> => {
	await Promise.all(
		temporaryDirectories.splice(0).map(async (directory): Promise<void> => {
			await removeDirectory(directory);
		}),
	);
};

describe('training data utilities', () => {
	afterEach(async (): Promise<void> => {
		await cleanTemporaryDirectories();
	});

	it('reads categorized records and honors limits', async (): Promise<void> => {
		const filePath = await createTrainingFile([record(1, 'network'), record(2, ''), record(3, 'database')]);
		const records = [];

		for await (const item of readTrainingRecords(filePath)) {
			records.push(item);
		}

		expect(records.map((item) => item.id)).toStrictEqual([1, 3]);

		const limited = [];

		for await (const item of readTrainingRecords(filePath, 1)) {
			limited.push(item);
		}

		expect(limited.map((item) => item.id)).toStrictEqual([1]);
	});

	it('rejects malformed records', async (): Promise<void> => {
		const filePath = await createTrainingFile([{id: 'not-a-number', text: 'x', callstack: 'y', category: 'z'}]);
		const iterate = async (): Promise<void> => {
			for await (const item of readTrainingRecords(filePath)) {
				expect(item.id).toBeDefined();
			}
		};

		await expect(iterate()).rejects.toThrow(/expected number/iu);
	});

	it('fits the vectorizer and collects categories in first-seen order', async (): Promise<void> => {
		const filePath = await createTrainingFile([record(1, 'network'), record(2, 'database'), record(3, 'network')]);
		const result = await preprocessData(filePath);

		expect(result.categories).toStrictEqual(['network', 'database']);
		expect(result.totalCount).toBe(3);
		expect(result.vectorizer.get('text 1')).toHaveLength(4);
	});
});

describe('Spinner', () => {
	it('reports progress, success, and failure through ora', (): void => {
		const spinner = new Spinner();

		spinner.update(1);
		spinner.start('Load', 4);
		spinner.start('Load', 4);
		spinner.update(0);
		spinner.update(2);
		spinner.update(4);
		spinner.success();
		spinner.success('ignored');
		spinner.fail('ignored');

		spinner.start('Predict');
		spinner.update(3);
		spinner.fail();

		expect(doubles.ora).toHaveBeenCalledTimes(2);

		const instances = doubles.ora.mock.results.map((result): SpinnerDoubleType => result.value as SpinnerDoubleType);
		const first = instances[0]?.text;
		const second = instances[1]?.text;

		expect(first).toBe('Load 4 of 4 (100%)');
		expect(second).toBe('Predict 3');
		expect(instances[0]?.render).toHaveBeenCalledTimes(2);
	});
});

describe('model persistence', () => {
	afterEach(async (): Promise<void> => {
		await cleanTemporaryDirectories();
	});

	it('saves and loads a model', async (): Promise<void> => {
		const directory = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'find-error-similarity-model-'));
		temporaryDirectories.push(directory);
		const model = createModel(2, 2);

		await saveModel(directory, model);
		const restored = await loadModel(directory);

		expect(restored).toBeDefined();

		model.dispose();
		restored.dispose();
	});

	it('adds context when loading a missing model fails', async (): Promise<void> => {
		const directory = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'find-error-similarity-model-'));
		temporaryDirectories.push(directory);

		await expect(loadModel(directory)).rejects.toThrow('Failed to load model');
	});
});

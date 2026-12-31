import * as fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs-node';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {createModel, prepareData, trainModel} from '../src/model.ts';
import {preprocessData} from '../src/util.ts';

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

const createTrainingFile = async (): Promise<string> => {
	const directory = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'find-error-similarity-'));
	temporaryDirectories.push(directory);
	const filePath = path.join(directory, 'training.json');
	const rows = [];

	for (let index = 0; index < 10; index += 1) {
		rows.push({
			id: index,
			text: index % 2 === 0 ? 'timeout network' : 'constraint database',
			callstack: index % 2 === 0 ? 'network stack' : 'database stack',
			category: index % 2 === 0 ? 'network' : 'database',
		});
	}

	await fs.promises.writeFile(filePath, rows.map((row) => JSON.stringify(row)).join('\n'), 'utf8');
	return filePath;
};

const createTinyDataset = (): {features: tf.Tensor2D; labels: tf.Tensor} => {
	const features = tf.tensor2d([
		[1, 0, 0, 0],
		[0, 1, 0, 0],
		[0, 0, 1, 0],
		[0, 0, 0, 1],
		[1, 0, 0, 0],
		[0, 1, 0, 0],
	]);
	const labels = tf.tensor2d([
		[1, 0],
		[0, 1],
		[1, 0],
		[0, 1],
		[1, 0],
		[0, 1],
	]);
	return {features, labels};
};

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

describe('model preparation', () => {
	afterEach(async (): Promise<void> => {
		await cleanTemporaryDirectories();
	});

	it('creates the expected dense network', (): void => {
		const model = createModel(2, 3);

		expect(model.layers).toHaveLength(6);
		expect(model.inputs[0]?.shape).toStrictEqual([null, 4]);
		expect(model.outputs[0]?.shape).toStrictEqual([null, 3]);

		model.dispose();
	});

	it('prepares feature and label tensors from the training file', async (): Promise<void> => {
		const filePath = await createTrainingFile();
		const preprocessed = await preprocessData(filePath);
		const result = await prepareData({filePath, preprocessed, maxLen: 3});

		expect(result.totalCount).toBe(10);
		expect(result.features.shape).toStrictEqual([10, 6]);
		expect(result.labels.shape).toStrictEqual([10, 2]);

		result.features.dispose();
		result.labels.dispose();
	});
});

describe('training', () => {
	it('trains silently with explicit options', async (): Promise<void> => {
		const {features, labels} = createTinyDataset();
		const result = await trainModel({
			features,
			labels,
			categories: ['network', 'database'],
			maxLen: 2,
			epochs: 1,
			showProgress: false,
		});

		expect(result.history.epoch).toHaveLength(1);

		result.model.dispose();
		features.dispose();
		labels.dispose();
	});

	it('trains with progress reporting', async (): Promise<void> => {
		const {features, labels} = createTinyDataset();
		const result = await trainModel({
			features,
			labels,
			categories: ['network', 'database'],
			maxLen: 2,
			epochs: 1,
		});

		expect(result.history.epoch).toHaveLength(1);
		expect(doubles.ora).toHaveBeenCalledWith('Train');

		result.model.dispose();
		features.dispose();
		labels.dispose();
	});
});

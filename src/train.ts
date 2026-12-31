import path from 'node:path';
import {prepareData, trainModel} from './model.ts';
import {preprocessData, saveModel, Spinner} from './util.ts';

const DATA_DIRECTORY = 'data';
const MAX_LENGTH = 50;

const main = async (): Promise<void> => {
	const filePath = path.join(DATA_DIRECTORY, 'traning_success.json');
	const spinner = new Spinner();
	const preprocessed = await preprocessData(filePath);
	const {features, labels} = await prepareData({filePath, preprocessed, maxLen: MAX_LENGTH, spinner});
	const {model} = await trainModel({
		features,
		labels,
		categories: preprocessed.categories,
		maxLen: MAX_LENGTH,
	});
	await saveModel(DATA_DIRECTORY, model);
};

try {
	await main();
} catch (error: unknown) {
	const message = error instanceof Error ? (error.stack ?? error.message) : 'Unknown error';
	process.stderr.write(`${message}\n`);
	process.exitCode = 1;
}

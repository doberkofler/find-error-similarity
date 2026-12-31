import path from 'node:path';
import {ErrorClassifier} from './classifier.ts';
import {loadModel, preprocessData, readTrainingRecords, Spinner} from './util.ts';

const DATA_DIRECTORY = 'data';
const MAX_LENGTH = 50;

const main = async (): Promise<void> => {
	const filePath = path.join(DATA_DIRECTORY, 'traning_success.json');
	const spinner = new Spinner();
	const {vectorizer, categories, totalCount} = await preprocessData(filePath);
	const model = await loadModel(DATA_DIRECTORY);
	const classifier = new ErrorClassifier(model, vectorizer, categories, MAX_LENGTH);

	spinner.start('Predict', totalCount);

	let successCount = 0;
	let failureCount = 0;
	let index = 0;

	for await (const data of readTrainingRecords(filePath)) {
		const result = classifier.predict(data.text, data.callstack);
		spinner.update(index);
		index += 1;

		if (result.category === data.category) {
			successCount += 1;
		} else {
			failureCount += 1;
		}
	}

	spinner.success(`${successCount} successes and ${failureCount} failures.`);
};

try {
	await main();
} catch (error: unknown) {
	const message = error instanceof Error ? (error.stack ?? error.message) : 'Unknown error';
	process.stderr.write(`${message}\n`);
	process.exitCode = 1;
}

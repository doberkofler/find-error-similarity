import * as fs from 'node:fs';
import path from 'node:path';
import readLine from 'node:readline';
import * as tf from '@tensorflow/tfjs-node';
import ora, {type Ora} from 'ora';
import {z} from 'zod';
import {type Document, TFIDFVectorizer} from './tfidfVectorizer.ts';
import {installTensorFlowNodeCompat} from './tfNodeCompat.ts';

installTensorFlowNodeCompat();

const trainingRecordSchema = z.object({
	id: z.number(),
	text: z.string(),
	callstack: z.string(),
	category: z.string(),
});

export type TrainingRecord = z.infer<typeof trainingRecordSchema>;

export type PreprocessedData = {
	readonly vectorizer: TFIDFVectorizer;
	readonly categories: string[];
	readonly totalCount: number;
};

export class Spinner {
	private title = '';
	private index = 0;
	private expectedTotal: number | null = null;
	private lastProgress = 0;
	private spinner: Ora | null = null;

	public start(title: string, expectedTotal?: number): void {
		this.title = title;
		this.index = 0;
		this.expectedTotal = expectedTotal ?? null;
		this.lastProgress = 0;

		this.spinner ??= ora(title).start();
	}

	public update(index: number): void {
		this.index = index;

		if (this.spinner) {
			if (this.expectedTotal !== null) {
				const progress = Math.round((index / this.expectedTotal) * 100);

				if (progress !== this.lastProgress) {
					this.spinner.text = `${this.title} ${index} of ${this.expectedTotal} (${progress}%)`;
					this.spinner.render();
					this.lastProgress = progress;
				}
			} else {
				this.spinner.text = `${this.title} ${index}`;
			}
		}
	}

	public success(title?: string): void {
		if (this.spinner) {
			this.spinner.succeed(title ?? `${this.title} (${this.index + 1})`);
			this.spinner = null;
		}
	}

	public fail(title?: string): void {
		if (this.spinner) {
			this.spinner.fail(title ?? 'Error');
			this.spinner = null;
		}
	}
}

/**
 * Read training records from a newline-delimited JSON file.
 *
 * @param filePath - Path to the newline-delimited JSON file.
 * @param limit - Maximum number of categorized records to yield.
 * @yields {TrainingRecord} Validated training records.
 */
export const readTrainingRecords = async function* readTrainingRecords(filePath: string, limit?: number): AsyncGenerator<TrainingRecord> {
	const fileStream = fs.createReadStream(filePath, {encoding: 'utf8'});
	const lineReader = readLine.createInterface({
		input: fileStream,
		crlfDelay: Number.POSITIVE_INFINITY,
	});

	let index = 0;

	try {
		for await (const line of lineReader) {
			const row = trainingRecordSchema.parse(JSON.parse(line));

			if (row.category.length > 0) {
				yield row;
				index += 1;
			}

			if (limit !== undefined && index >= limit) {
				break;
			}
		}
	} finally {
		lineReader.close();
		fileStream.destroy();
	}
};

/**
 * Load the training records and fit the TF-IDF vectorizer.
 *
 * @param filePath - Path to the newline-delimited JSON training file.
 * @param maxData - Maximum number of records to read.
 * @returns The fitted vectorizer, category labels, and processed record count.
 */
export const preprocessData = async (filePath: string, maxData?: number): Promise<PreprocessedData> => {
	const categories: string[] = [];
	const vectorizer = new TFIDFVectorizer();
	const documents: Document[] = [];
	let totalCount = 0;

	for await (const data of readTrainingRecords(filePath, maxData)) {
		documents.push(data);
		totalCount += 1;

		if (!categories.includes(data.category)) {
			categories.push(data.category);
		}
	}

	vectorizer.fit(documents);

	return {vectorizer, categories, totalCount};
};

/**
 * Save the trained model.
 *
 * @param directory - Directory that receives the model files.
 * @param model - Trained model to save.
 * @returns Resolves after the model has been written.
 */
export const saveModel = async (directory: string, model: tf.LayersModel): Promise<void> => {
	const resolvedDirectory = path.resolve(directory);
	await fs.promises.mkdir(resolvedDirectory, {recursive: true});
	await model.save(`file://${resolvedDirectory}`);
};

/**
 * Load the trained model.
 *
 * @param directory - Directory containing the saved model files.
 * @returns The loaded model.
 */
export const loadModel = async (directory: string): Promise<tf.LayersModel> => {
	const resolvedDirectory = path.resolve(directory);

	try {
		return await tf.loadLayersModel(`file://${resolvedDirectory}/model.json`);
	} catch (error: unknown) {
		throw new Error(`Failed to load model from ${resolvedDirectory}`, {cause: error});
	}
};

import * as tf from '@tensorflow/tfjs-node';
import {type ModelFitArgs} from '@tensorflow/tfjs-layers';
import ora, {type Ora} from 'ora';
import {installTensorFlowNodeCompat} from './tfNodeCompat.ts';
import {type PreprocessedData, readTrainingRecords, type Spinner} from './util.ts';

installTensorFlowNodeCompat();

export type PreparedData = {
	readonly features: tf.Tensor2D;
	readonly labels: tf.Tensor;
	readonly totalCount: number;
};

export type PrepareDataOptions = {
	readonly filePath: string;
	readonly preprocessed: PreprocessedData;
	readonly maxLen: number;
	readonly maxData?: number;
	readonly spinner?: Spinner;
};

export type TrainModelOptions = {
	readonly features: tf.Tensor2D;
	readonly labels: tf.Tensor;
	readonly categories: readonly string[];
	readonly maxLen: number;
	readonly epochs?: number;
	readonly showProgress?: boolean;
};

export type TrainModelResult = {
	readonly model: tf.LayersModel;
	readonly history: tf.History;
};

/**
 * Convert the training dataset into feature and label tensors.
 *
 * @param options - Dataset, vectorizer, and bounds used to build the tensors.
 * @returns Feature and label tensors and the processed record count.
 */
export const prepareData = async (options: PrepareDataOptions): Promise<PreparedData> => {
	const {filePath, preprocessed, maxLen, maxData, spinner} = options;
	spinner?.start('Prepare vectors to train the model', preprocessed.totalCount);

	const sequences: number[][] = [];
	const categoryIndices: number[] = [];
	let totalCount = 0;

	for await (const data of readTrainingRecords(filePath, maxData)) {
		const errorVector = preprocessed.vectorizer.get(data.text).slice(0, maxLen);
		const callstackVector = preprocessed.vectorizer.get(data.callstack).slice(0, maxLen);
		sequences.push([...errorVector, ...callstackVector]);
		categoryIndices.push(preprocessed.categories.indexOf(data.category));
		spinner?.update(totalCount);
		totalCount += 1;
	}

	const features = tf.tensor2d(sequences);
	const labels = tf.oneHot(tf.tensor1d(categoryIndices, 'int32'), preprocessed.categories.length);
	spinner?.success();

	return {features, labels, totalCount};
};

/**
 * Create the multi-class classification model.
 *
 * @param inputSize - Maximum feature length for either input text.
 * @param categoryCount - Number of output categories.
 * @returns Compiled, untrained model.
 */
export const createModel = (inputSize: number, categoryCount: number): tf.LayersModel => {
	const model = tf.sequential();

	model.add(tf.layers.dense({inputShape: [inputSize * 2], units: 64, activation: 'relu'}));
	model.add(tf.layers.dense({units: 128, activation: 'relu'}));
	model.add(tf.layers.dense({units: 64, activation: 'relu'}));
	model.add(tf.layers.dense({units: 32, activation: 'relu'}));
	model.add(tf.layers.dense({units: 16, activation: 'relu'}));
	model.add(tf.layers.dense({units: categoryCount, activation: 'softmax'}));

	model.compile({
		optimizer: 'adam',
		loss: 'categoricalCrossentropy',
		metrics: ['accuracy'],
	});

	return model;
};

const createEpochCallback = (epochs: number, batchSize: number, samplesPerEpoch: number, showProgress: boolean): tf.CustomCallback => {
	let spinnerEpoch: Ora | null = null;
	let currentEpoch = 0;
	const totalBatchesPerEpoch = Math.max(1, Math.ceil((samplesPerEpoch * (1 - 0.2)) / batchSize));

	return new tf.CustomCallback({
		onEpochBegin: (epoch): void => {
			currentEpoch = epoch;
			if (showProgress) {
				spinnerEpoch = ora('').start();
			}
		},
		onBatchEnd: (batch, logs): void => {
			if (!spinnerEpoch) {
				return;
			}

			const progress = Math.min(Math.round((batch / totalBatchesPerEpoch) * 100), 100);
			spinnerEpoch.text = `Epoch ${currentEpoch + 1}/${epochs} (${progress}%) - Loss: ${logs?.['loss']?.toFixed(4)}`;
		},
		onEpochEnd: (epoch, logs): void => {
			if (spinnerEpoch) {
				spinnerEpoch.succeed(`Epoch ${epoch + 1} completed - Loss: ${logs?.['loss']?.toFixed(4)}, Val Loss: ${logs?.['val_loss']?.toFixed(4)}`);
				spinnerEpoch = null;
			}
		},
	});
};

/**
 * Train the classification model.
 *
 * @param options - Tensors, labels, and training configuration.
 * @returns The trained model and its training history.
 */
export const trainModel = async (options: TrainModelOptions): Promise<TrainModelResult> => {
	const {features, labels, categories, maxLen, epochs = 50, showProgress = true} = options;
	const model = createModel(maxLen, categories.length);
	const batchSize = 8;
	const validationSplit = 0.2;
	const [samplesPerEpoch] = features.shape;
	const callback = createEpochCallback(epochs, batchSize, samplesPerEpoch, showProgress);

	const fitArgs: ModelFitArgs = {
		epochs,
		batchSize,
		validationSplit,
		callbacks: [tf.callbacks.earlyStopping({patience: 5, monitor: 'val_loss'}), callback],
	};
	// tfjs-layers does not export the ModelLoggingVerbosity enum from its package root.
	Object.assign(fitArgs, {verbose: 0});
	const history = await model.fit(features, labels, fitArgs);

	const trainedEpochs = history.epoch.length;
	const lossHistory = history.history['loss'];
	const valLossHistory = history.history['val_loss'];
	const finalLoss = Array.isArray(lossHistory) ? lossHistory.at(-1) : undefined;
	const finalValLoss = Array.isArray(valLossHistory) ? valLossHistory.at(-1) : finalLoss;
	const lossRatio = typeof finalValLoss === 'number' && typeof finalLoss === 'number' ? finalValLoss / finalLoss : null;
	const lossRatioText = lossRatio === null ? '' : ` with a loss ratio of ${lossRatio.toFixed(2)}. (≈ 1.0 → Good fit, > 1.2 → Overfitting, < 0.8 → Underfitting`;

	if (showProgress) {
		const spinner = ora('Train').start();
		spinner.succeed(`Trained completed after ${trainedEpochs} epochs${lossRatioText}`);
	}

	return {model, history};
};

import * as tf from '@tensorflow/tfjs-node';
import {type TFIDFVectorizer} from './tfidfVectorizer.ts';
import {installTensorFlowNodeCompat} from './tfNodeCompat.ts';

installTensorFlowNodeCompat();

type CategoryConfidence = {
	readonly category: string;
	readonly confidence: number;
};

export type PredictionResult = {
	readonly category: string;
	readonly confidence: number;
	readonly allPredictions: CategoryConfidence[];
};

const findMaxIndex = (scores: readonly number[]): number => {
	let maxIndex = 0;
	let maxScore = scores[0] ?? Number.NEGATIVE_INFINITY;

	for (let index = 1; index < scores.length; index += 1) {
		const score = scores[index] ?? Number.NEGATIVE_INFINITY;

		if (score > maxScore) {
			maxScore = score;
			maxIndex = index;
		}
	}

	return maxIndex;
};

export class ErrorClassifier {
	private readonly model: tf.LayersModel;
	private readonly vectorizer: TFIDFVectorizer;
	private readonly categories: readonly string[];
	private readonly maxLen: number;

	public constructor(model: tf.LayersModel, vectorizer: TFIDFVectorizer, categories: readonly string[], maxLen: number) {
		this.model = model;
		this.vectorizer = vectorizer;
		this.categories = categories;
		this.maxLen = maxLen;
	}

	/**
	 * Predict the category for a single error.
	 *
	 * @param text - Error message text.
	 * @param callstack - Error callstack text.
	 * @returns The winning category, its confidence, and all category scores.
	 */
	public predict(text: string, callstack: string): PredictionResult {
		if (this.categories.length === 0) {
			throw new Error('Categories not loaded');
		}

		const textVector = this.vectorizer.get(text).slice(0, this.maxLen);
		const callstackVector = this.vectorizer.get(callstack).slice(0, this.maxLen);
		const features = [...textVector, ...callstackVector];
		const inputTensor = tf.tensor2d([features]);
		const rawOutput = this.model.predict(inputTensor);
		const outputTensors: tf.Tensor[] = Array.isArray(rawOutput) ? rawOutput : [rawOutput];

		try {
			const [predictionTensor] = outputTensors;

			if (predictionTensor === undefined) {
				throw new Error('Model returned no predictions');
			}

			const scores = [...predictionTensor.dataSync()];
			const maxIndex = findMaxIndex(scores);
			const predictedCategory = this.categories[maxIndex];

			if (predictedCategory === undefined) {
				throw new Error('Model returned more scores than categories');
			}

			const allPredictions = this.categories
				.map((category, index) => ({
					category,
					confidence: scores[index] ?? 0,
				}))
				.sort((left, right) => right.confidence - left.confidence);

			return {
				category: predictedCategory,
				confidence: scores[maxIndex] ?? 0,
				allPredictions,
			};
		} finally {
			inputTensor.dispose();

			for (const tensor of outputTensors) {
				tensor.dispose();
			}
		}
	}
}

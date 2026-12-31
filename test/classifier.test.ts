import * as tf from '@tensorflow/tfjs-node';
import {describe, expect, it} from 'vitest';
import {ErrorClassifier} from '../src/classifier.ts';
import {createModel} from '../src/model.ts';
import {TFIDFVectorizer} from '../src/tfidfVectorizer.ts';

describe('ErrorClassifier', () => {
	it('throws when no categories are configured', (): void => {
		const model = createModel(2, 2);
		const vectorizer = new TFIDFVectorizer();
		const classifier = new ErrorClassifier(model, vectorizer, [], 2);

		expect(() => classifier.predict('text', 'stack')).toThrow('Categories not loaded');

		model.dispose();
	});

	it('scores every category and sorts predictions by confidence', (): void => {
		const model = createModel(2, 2);
		const vectorizer = new TFIDFVectorizer();
		vectorizer.fit([
			{id: 1, text: 'timeout network'},
			{id: 2, text: 'constraint database'},
		]);
		const classifier = new ErrorClassifier(model, vectorizer, ['network', 'database'], 2);

		const result = classifier.predict('timeout', 'network stack');

		expect(result.allPredictions).toHaveLength(2);
		expect(result.allPredictions.map((prediction) => prediction.category).sort()).toStrictEqual(['database', 'network']);
		expect(result.allPredictions[0]?.confidence ?? 0).toBeGreaterThanOrEqual(result.allPredictions[1]?.confidence ?? 0);
		expect(result.confidence).toBeGreaterThanOrEqual(0);
		expect(result.confidence).toBeLessThanOrEqual(1);

		model.dispose();
	});

	it('rejects model output that has more scores than categories', (): void => {
		const model = createModel(1, 3);
		const outputLayer = model.layers.at(-1);
		const kernel = tf.zeros([16, 3]);
		const bias = tf.tensor1d([0, 0, 1]);

		outputLayer?.setWeights([kernel, bias]);
		kernel.dispose();
		bias.dispose();

		const vectorizer = new TFIDFVectorizer();
		vectorizer.fit([{id: 1, text: 'timeout'}]);
		const classifier = new ErrorClassifier(model, vectorizer, ['network', 'database'], 1);

		expect(() => classifier.predict('timeout', 'stack')).toThrow('Model returned more scores than categories');

		model.dispose();
	});
});

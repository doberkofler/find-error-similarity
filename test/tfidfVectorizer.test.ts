import {describe, expect, it} from 'vitest';
import {TFIDFVectorizer} from '../src/tfidfVectorizer.ts';

describe('TFIDFVectorizer', () => {
	it('weights terms that appear in fewer documents higher', (): void => {
		const vectorizer = new TFIDFVectorizer();
		vectorizer.fit([
			{id: 1, text: 'alpha beta'},
			{id: 2, text: 'beta gamma'},
			{id: 3, text: 'constructor'},
		]);

		const vector = vectorizer.get('alpha beta');

		expect(vector).toHaveLength(4);
		expect(vector[0]).toBeCloseTo(Math.log(3 / 2) / 2 + 0.5);
		expect(vector[1]).toBeCloseTo(0.5);
		expect(vector[2]).toBe(0);
		expect(vector[3]).toBe(0);
	});

	it('normalizes term frequencies and ignores empty or unknown text', (): void => {
		const vectorizer = new TFIDFVectorizer();
		vectorizer.fit([
			{id: 1, text: 'alpha alpha alpha'},
			{id: 2, text: 'alpha beta'},
		]);

		expect(vectorizer.get('')).toStrictEqual([0, 0]);
		expect(vectorizer.get('unknown')).toStrictEqual([0, 0]);
		expect(vectorizer.get('  alpha   alpha  ')[0]).toBeCloseTo((Math.log(2 / 3) + 1) * (2 / 2));
		expect(vectorizer.get('alpha alpha beta')[1]).toBeCloseTo(1 / 3);
	});

	it('returns an empty vector before fitting', (): void => {
		const vectorizer = new TFIDFVectorizer();

		expect(vectorizer.get('anything')).toStrictEqual([]);
	});
});

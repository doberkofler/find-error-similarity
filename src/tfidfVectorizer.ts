export type Document = {
	readonly id: number;
	readonly text: string;
};

type VocabularyEntry = {
	readonly index: number;
	readonly idf: number;
};

const tokenize = (text: string): string[] =>
	text
		.toLowerCase()
		.split(/\s+/u)
		.filter((term) => term.length > 0);

export class TFIDFVectorizer {
	private readonly vocabulary = new Map<string, VocabularyEntry>();

	public fit(documents: readonly Document[]): void {
		const documentCount = documents.length;
		const documentFrequency = new Map<string, number>();

		for (const document of documents) {
			// NOTE: the token "constructor" collides with prototype properties.
			const terms = tokenize(document.text).map((term) => (term === 'constructor' ? 'constructoR' : term));

			for (const term of new Set(terms)) {
				documentFrequency.set(term, (documentFrequency.get(term) ?? 0) + 1);
			}
		}

		let index = 0;
		for (const [term, frequency] of documentFrequency) {
			const idf = Math.log(documentCount / (1 + frequency)) + 1;
			this.vocabulary.set(term, {index, idf});
			index += 1;
		}
	}

	public get(text: string): number[] {
		const terms = tokenize(text);
		const termFrequency = new Map<string, number>();
		const vector = Array.from({length: this.vocabulary.size}, () => 0);

		for (const term of terms) {
			termFrequency.set(term, (termFrequency.get(term) ?? 0) + 1);
		}

		for (const [term, frequency] of termFrequency) {
			const entry = this.vocabulary.get(term);

			if (entry !== undefined) {
				const tf = frequency / terms.length;
				vector[entry.index] = tf * entry.idf;
			}
		}

		return vector;
	}
}

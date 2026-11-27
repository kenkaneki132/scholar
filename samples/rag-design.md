# Designing Retrieval-Augmented Generation Systems

## Why retrieval

Large language models answer from what they absorbed during training, which goes stale and rarely includes private documents. Retrieval-augmented generation fetches relevant passages at question time and places them in the prompt, so answers can be grounded in current, private sources and can cite them. Retrieval quality caps answer quality: if the right passage is not retrieved, no prompt engineering will recover it.

## Chunking

Documents must be split into chunks small enough to embed precisely and to fit several into a prompt. Fixed-size windows of a few hundred tokens with overlap are simple and predictable, but they cut sentences and ideas in half. Sentence-aware chunking packs whole sentences until a size limit, which keeps each chunk readable. Structure-aware chunking follows headings and sections. Smaller chunks raise precision but lose surrounding context; a common remedy is to retrieve small chunks and then expand to their neighbours before generation.

## Lexical and dense retrieval

BM25 is a lexical ranking function that scores documents by term frequency, inverse document frequency and length normalization. It excels when the query shares exact words with the answer, such as error codes, product names or rare technical terms, and it needs no training. Its weakness is vocabulary mismatch: a question about "lowering cloud spend" will not match a passage about "reducing infrastructure costs".

Dense retrieval embeds queries and passages into vectors with a neural encoder and ranks by cosine similarity. Because similar meanings land near each other, dense retrieval handles paraphrases and synonyms. It can miss exact identifiers and depends on the encoder's training domain. Many encoders, such as the BGE family, expect a short instruction prefix on queries but not on passages.

## Hybrid search and fusion

Hybrid search runs lexical and dense retrieval together and merges the results. Score scales differ between the two systems, so averaging raw scores is fragile. Reciprocal rank fusion avoids the problem by using only ranks: each document receives one over a constant plus its rank from each list, and the sums are sorted. A constant of sixty is the common default. Fusion usually beats either retriever alone because their errors are different.

## Reranking

A cross-encoder reranker reads the query and a candidate passage together and outputs a relevance score. It is far more accurate than comparing two independent embeddings, but it is too slow to run over a whole corpus, so it is applied only to the top twenty to fifty candidates from the first stage. The two-stage pattern of cheap recall followed by expensive precision appears throughout search engineering.

## Evaluation

Retrieval should be measured before generation. Recall at k asks whether the relevant passage appears in the top k results. Mean reciprocal rank rewards placing it first. Normalized discounted cumulative gain handles graded relevance. Labeled queries are expensive, so teams bootstrap evaluation sets synthetically by generating questions from passages and treating the source passage as the answer. Synthetic sets built from copied keywords flatter lexical search, so they should be complemented with paraphrased questions written by people.

Generation quality is evaluated separately: is the answer faithful to the retrieved context, does it cite correctly, and does it refuse when the context lacks the answer? Tracking these metrics per release turns retrieval tuning from guesswork into engineering.

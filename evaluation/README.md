# Evaluating the RAG pipeline

The goal is to understand **why** the system retrieves a passage, not only whether the chatbot replies. Every run measures five checks:

| Check | What to check | How it is measured |
| --- | --- | --- |
| Ingestion | Number of chunks indexed | Chunks and pages per document, from the index |
| Retrieval | Are the top-k chunks relevant? | Hit rate@k, MRR, precision@k against labelled source/page; plus a "your check" column for manual review |
| Grounding | Does the answer stay within the documents? | LLM judge checks every claim against the passages (`--judge`); expected key facts present |
| Citations | Do the page references match? | Share of cited passages that come from the expected source/page; invalid citation numbers |
| Abstention | Does it admit when information is missing? | Unanswerable questions must return "I could not find this in the documents." |

## Run it on the sample documents

```bash
python -m evaluation.run_eval --retrieval-only   # retrieval metrics only, cheapest
python -m evaluation.run_eval                    # + answers, citations, abstention
python -m evaluation.run_eval --judge --sleep 7  # + grounding scored by an LLM judge
```

The golden set is `golden_samples.jsonl`: 10 single-document questions, 2 multi-document questions and 3 questions whose answer is not in the documents. Reports are written to `evaluation/results/` (ignored by git; copy a final one into the main README).

## Run it on your own PDF

1. Write 10 to 20 questions about the PDF in a file such as `my_questions.jsonl`. For each, note the page that holds the answer, and add 3 questions the PDF cannot answer:

   ```json
   {"id": "p1", "question": "What is the main objective of the paper?", "answerable": true, "expected": [{"source": "paper.pdf", "page": 1}]}
   {"id": "p2", "question": "Which dataset was used for evaluation?", "answerable": true, "expected": [{"source": "paper.pdf", "page": 6}], "key_facts": ["CEDAR"]}
   {"id": "p3", "question": "What is the authors' salary?", "answerable": false, "expected": []}
   ```

2. Run `python -m evaluation.run_eval --docs paper.pdf --questions my_questions.jsonl --judge`.
3. Open the report, fill in the "Your check: relevant?" column for the top passages, and note for each miss **why** it happened (chunk too large, wrong section ranked higher, question worded differently from the text, table or figure not extracted).

## Experiments worth running

Change one setting in `.env`, re-run, and compare the summary tables:

- `CHUNK_SIZE` 500 vs 1000 vs 1500 (with `CHUNK_OVERLAP` about 15% of it)
- `TOP_K` 3 vs 5 vs 8
- `USE_MMR=true`
- `MIN_SIMILARITY` 0.1 vs 0.2 vs 0.3 (watch abstention vs answered questions)
- `EMBEDDING_MODEL=text-embedding-3-large`
- `VECTOR_STORE` faiss vs chroma vs qdrant (retrieval quality should be nearly identical; the embedding model decides it)

## Free-tier note

With the default free setup (Gemini + local embeddings), a full run with `--judge` makes about 30 Gemini requests for the 15 sample questions. Add `--sleep 7` to stay under the free tier's requests-per-minute limit; the client also retries automatically when it is rate-limited.

## Cross-lingual search benchmark

`benchmark_xlingual.py` compares the search modes on public data: [XQuAD](https://github.com/google-deepmind/xquad) (CC BY-SA 4.0), 240 Wikipedia paragraphs with 1190 questions professionally translated into 11 languages. The paragraphs are indexed in one language (English by default) and the same questions are asked in every language.

```bash
python -m evaluation.benchmark_xlingual --no-rerank        # fast: 5 to 10 minutes on a laptop
python -m evaluation.benchmark_xlingual                    # + reranker: much slower on CPU
python -m evaluation.benchmark_xlingual --languages en de hi --max-questions 100
python -m evaluation.benchmark_xlingual --corpus-lang de   # German paragraphs instead
```

| Method | What it does |
| --- | --- |
| `exact` | Ctrl+F: the whole question as one literal phrase |
| `keyword` | BM25 over words |
| `vector` | Multilingual embeddings (`EMBEDDING_MODEL`) |
| `hybrid-equal` | BM25 + vector, merged with Reciprocal Rank Fusion, equal weights (first version) |
| `hybrid` | Same, but the BM25 list is weighted by query-term coverage and ignored below 50% coverage (the default) |
| `hybrid+rerank` | Hybrid, then the cross-encoder re-scores the top 20 |

It reports Recall@1, Recall@5, MRR@10 and milliseconds per query per language, as Markdown and JSON in `evaluation/results/`. The data is downloaded on first use into `data/xquad/` and is not committed.

Things to keep in mind when reading the numbers:
- The English questions come from SQuAD, whose annotators wrote them while reading the paragraph, so they reuse its words. Keyword search looks very strong on English for that reason. The cross-language rows are the interesting ones.
- Ctrl+F with a whole question almost never matches. That is the everyday problem this project solves, not a tuned-to-lose baseline.
- The paragraphs are clean text, so this measures retrieval only, not PDF extraction or OCR.
- The 200-question sample is fixed (seed 0) and the same for every language and method.

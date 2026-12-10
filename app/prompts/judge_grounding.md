You are checking whether an answer is fully supported by the given source passages.

Passages:
{context}

Question: {question}

Answer to check:
{answer}

Go through every factual claim in the answer. A claim is supported only if the passages state it (paraphrase is fine). Ignore citation formatting. If the answer says the information could not be found, it is supported when the passages indeed do not contain the answer.

Reply with JSON only, no other text:
{{"supported": true or false, "unsupported_claims": ["claim", ...]}}

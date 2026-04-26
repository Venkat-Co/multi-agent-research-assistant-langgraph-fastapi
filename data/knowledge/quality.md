The evaluation harness builds a dataset of 200 deterministic questions.
Faithfulness is approximated with lexical support against cited evidence when RAGAS is unavailable.
Answer relevance measures required keyword coverage.
The regression gate fails if faithfulness drops below 0.78, relevance below 0.78, or average latency rises above 3000 milliseconds.
Repeated queries are cached in memory for 10 minutes to reduce latency.

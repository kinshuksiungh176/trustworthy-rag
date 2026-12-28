# Evaluation (tfidf_anthropic_k5_min0.1)

| Metric | Value |
|---|---|
| n_questions | 40 |
| hit_rate@k | 1.0 |
| recall@k | 1.0 |
| mrr | 0.938 |
| citation_precision | 0.985 |
| faithfulness | 0.97 |
| false_abstention_rate | 0.057 |
| correct_abstention_rate | 1.0 |
| latency_p50_ms | 1496 |
| latency_p95_ms | 2645 |
| total_input_tokens | 40947 |
| total_output_tokens | 2356 |

## Questions needing attention

- **a24**: Which eating habit is listed as increasing the chance of getting hypertension? | abstained=True | retrieved=['alzheimers_dementia_about.html', 'high_blood_pressure_about.html', 'high_blood_pressure_about.html']
- **b04**: What type of specialist is trained to treat arthritis and is also the doctor who can diagnose lupus? | abstained=False | retrieved=['lupus_about.html', 'lupus_about.html', 'lupus_about.html']
- **c04**: What forms of dialysis are there, and at what point does someone need it? | abstained=True | retrieved=['asthma_about.html', 'kidney_disease_about.html', 'arthritis_basics.html']

# Evaluation (tfidf_anthropic_k5_min0.05)

| Metric | Value |
|---|---|
| n_questions | 40 |
| hit_rate@k | 1.0 |
| recall@k | 1.0 |
| mrr | 0.938 |
| citation_precision | 0.985 |
| faithfulness | 0.971 |
| false_abstention_rate | 0.029 |
| correct_abstention_rate | 1.0 |
| latency_p50_ms | 1440 |
| latency_p95_ms | 3117 |
| total_input_tokens | 44497 |
| total_output_tokens | 2551 |

## Questions needing attention

- **a24**: Which eating habit is listed as increasing the chance of getting hypertension? | abstained=True | retrieved=['alzheimers_dementia_about.html', 'high_blood_pressure_about.html', 'high_blood_pressure_about.html']
- **b04**: What type of specialist is trained to treat arthritis and is also the doctor who can diagnose lupus? | abstained=False | retrieved=['lupus_about.html', 'lupus_about.html', 'lupus_about.html']

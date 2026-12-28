# Evaluation (sentence_anthropic_k5_min0.52)

| Metric | Value |
|---|---|
| n_questions | 40 |
| hit_rate@k | 1.0 |
| recall@k | 0.986 |
| mrr | 0.977 |
| citation_precision | 1.0 |
| faithfulness | 0.968 |
| false_abstention_rate | 0.114 |
| correct_abstention_rate | 1.0 |
| latency_p50_ms | 1441 |
| latency_p95_ms | 3553 |
| total_input_tokens | 37614 |
| total_output_tokens | 2311 |

## Questions needing attention

- **a07**: What proportion of American adults has at least one long-lasting health condition? | abstained=False | retrieved=['chronic_disease_about.html', 'chronic_disease_about.html', 'heart_disease_about.html']
- **a08**: From what age should someone raise the topic of colorectal cancer screening with their doctor? | abstained=True | retrieved=['colorectal_cancer_about.html', 'colorectal_cancer_about.html', 'cancer.html']
- **a11**: Can epilepsy be passed from one person to another through contact? | abstained=True | retrieved=['epilepsy_about.html', 'epilepsy_about.html', 'epilepsy_about.html']
- **a25**: How often do the kidneys filter the body's entire blood volume? | abstained=True | retrieved=['kidney_disease_about.html', 'kidney_disease_about.html', 'kidney_disease_about.html']
- **c04**: What forms of dialysis are there, and at what point does someone need it? | abstained=True | retrieved=['kidney_disease_about.html', 'kidney_disease_about.html', 'alzheimers_dementia_about.html']

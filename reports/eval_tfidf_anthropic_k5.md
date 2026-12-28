# Evaluation (tfidf_anthropic_k5)

| Metric | Value |
|---|---|
| n_questions | 40 |
| hit_rate@k | 1.0 |
| recall@k | 1.0 |
| mrr | 0.938 |
| citation_precision | 0.982 |
| faithfulness | 0.964 |
| false_abstention_rate | 0.2 |
| correct_abstention_rate | 1.0 |
| latency_p50_ms | 1402 |
| latency_p95_ms | 2395 |
| total_input_tokens | 33049 |
| total_output_tokens | 2011 |

## Questions needing attention

- **a16**: Into which two broad categories are lung cancers divided? | abstained=True | retrieved=['lung_cancer_about.html', 'breast_cancer_about.html', 'lung_cancer_about.html']
- **a18**: What fraction of U.S. adults is affected by obesity? | abstained=True | retrieved=['obesity_php_about.html', 'obesity_php_about.html', 'arthritis_basics.html']
- **a21**: What portion of strokes could be avoided? | abstained=True | retrieved=['stroke_about.html', 'stroke_about.html', 'alzheimers_dementia_about.html']
- **a24**: Which eating habit is listed as increasing the chance of getting hypertension? | abstained=True | retrieved=['alzheimers_dementia_about.html', 'high_blood_pressure_about.html', 'high_blood_pressure_about.html']
- **b03**: What share of US adults has obesity, and which joint disease lists carrying excess weight as a controllable risk factor? | abstained=True | retrieved=['obesity_php_about.html', 'obesity_php_about.html', 'arthritis_basics.html']
- **b04**: What type of specialist is trained to treat arthritis and is also the doctor who can diagnose lupus? | abstained=False | retrieved=['lupus_about.html', 'lupus_about.html', 'lupus_about.html']
- **c01**: In what ways can asthma medicine be taken, and which specific drugs are prescribed for it? | abstained=True | retrieved=['asthma_about.html', 'heart_disease_about.html', 'alzheimers_dementia_about.html']
- **c04**: What forms of dialysis are there, and at what point does someone need it? | abstained=True | retrieved=['asthma_about.html', 'kidney_disease_about.html', 'arthritis_basics.html']

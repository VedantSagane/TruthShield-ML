# TruthShield — Viva / Interview Preparation

## 30-second explanation
TruthShield is an educational machine-learning dashboard with two independent classifiers. The news module converts text into TF-IDF features and uses Logistic Regression. The URL module extracts structural URL features and uses Random Forest. Streamlit provides the interface, while Model Lab reports holdout metrics and confusion matrices.

## Common questions
**1. Why TF-IDF?**  
It represents text numerically and gives more weight to terms that are informative in a document relative to the corpus.

**2. Why Logistic Regression for text?**  
It is a strong, interpretable baseline for sparse text features and binary classification.

**3. Why Random Forest for URLs?**  
It can model non-linear relationships among engineered numeric and binary URL features and provides feature-importance estimates.

**4. What is precision?**  
Among items predicted positive, the fraction that are actually positive.

**5. What is recall?**  
Among actual positive items, the fraction the model correctly identifies.

**6. What is F1 score?**  
The harmonic mean of precision and recall.

**7. What is a confusion matrix?**  
A table comparing actual and predicted classes, showing correct and incorrect classifications by class.

**8. What is the limitation of this project?**  
The included data is small and illustrative. The URL model does not check live website reputation or page contents. The news model does not independently fact-check claims.

**9. How would you improve it?**  
Use larger licensed datasets, deduplicate samples, test on an external dataset, compare algorithms, tune thresholds, monitor drift, and integrate trusted external verification services with appropriate safeguards.

**10. Does a high confidence score prove a story is true or a URL is safe?**  
No. It is a model score based on learned patterns, not independent verification.

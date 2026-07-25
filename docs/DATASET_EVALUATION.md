# Dataset Evaluation

## Objective

The objective of this evaluation is to select a financial fraud dataset suitable for:

- Advanced statistical analysis using R
- Machine learning using Python
- PostgreSQL-based data engineering
- Explainable fraud detection
- Time-based and behavioural analysis

## Candidate Datasets

1. PaySim
2. IEEE-CIS Fraud Detection
3. ULB Credit Card Fraud Detection

## Comparison

| Criterion | PaySim | IEEE-CIS | ULB |
|---|---|---|---|
| Approximate Transactions | 6.36 million | 590,540 training transactions | 284,807 |
| Approximate Features | 11 columns | Around 400 combined columns | 31 columns |
| Dataset Type | Synthetic mobile-money transactions | Real-world e-commerce transactions | Real credit-card transactions |
| Feature Interpretability | High | Medium | Low |
| Missing-Value Complexity | Low to moderate | Very high | Low |
| Class Imbalance | Severe | Severe | Extremely severe |
| Statistical Analysis Potential | High | Medium | Low |
| Machine-Learning Potential | High | Very high | Medium to high |
| Time-Based Analysis | Supported using transaction steps | Supported using transaction time | Limited to two days |
| Computational Difficulty | Medium to high | Very high | Medium |
| Suitable for IntelliRisk V1 | Yes | No | No |

## PaySim

### Advantages

- Contains business-readable transaction fields.
- Supports transaction-type and amount analysis.
- Provides sender and receiver balance information.
- Contains temporal transaction steps.
- Suitable for statistical inference and machine learning.
- Large enough to demonstrate scalable processing.
- Supports supervised fraud classification and anomaly detection.

### Limitations

- The data is synthetic rather than directly collected from a production system.
- Fraud behaviour is determined by simulator assumptions.
- The complete dataset may require chunk-based processing.
- Its conclusions cannot automatically be generalized to every financial institution.

## IEEE-CIS

### Advantages

- Rich and complex feature set.
- Strong choice for advanced machine-learning experimentation.
- Supports identity and transaction feature engineering.
- Closer to a difficult real-world data-science problem.

### Limitations

- Contains hundreds of columns.
- Has extensive missing data.
- Many features are anonymized.
- Requires substantial memory and preprocessing.
- Too complex for the first IntelliRisk implementation.

## ULB Credit Card Fraud Dataset

### Advantages

- Real financial transactions.
- Widely used for fraud-detection benchmarking.
- Easy to load and begin modelling.
- Useful for studying severe class imbalance.

### Limitations

- Most features are anonymized PCA components.
- Business interpretation is difficult.
- Covers only two days of activity.
- Limited suitability for meaningful group and behavioural statistics.
- Provides fewer opportunities for database and system design.

## Final Decision

PaySim will be used as the primary dataset for IntelliRisk Version 1.

It provides the best balance between:

- Statistical interpretability
- Machine-learning potential
- Data-engineering complexity
- Fraud-analysis relevance
- Explainable business insights

IEEE-CIS may be added later as an advanced model benchmark.

The ULB dataset may be used later to test whether the machine-learning pipeline can support a second dataset with a different schema.

## Important Limitation

Because PaySim is synthetic, IntelliRisk will be presented as an educational and research-oriented fraud intelligence platform rather than a production-ready banking decision system.
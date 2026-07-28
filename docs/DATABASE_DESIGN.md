# Database Design

## Design Goals

The IntelliRisk database should:

- Store financial transactions reliably.
- Avoid unnecessary duplication.
- Support ACID properties.
- Allow R and Python to share data.
- Preserve prediction history.
- Store statistical analysis results.
- Support fast queries for APIs and dashboards.
- Keep the system auditable and reproducible.

## Core Entities

The first version of IntelliRisk will contain these main entities:

1. Accounts
2. Transaction Types
3. Transactions
4. Model Versions
5. Fraud Predictions
6. Statistical Results
7. Alerts

## Entity Relationships

### Accounts and Transactions

One account can participate in many transactions.

An account can appear as:

- the origin account,
- the destination account,
- or both across different transactions.

Therefore, the transactions table will contain two foreign keys referencing the accounts table:

- `origin_account_id`
- `destination_account_id`

### Transaction Types and Transactions

One transaction type can belong to many transactions.

Examples of transaction types include:

- PAYMENT
- TRANSFER
- CASH_OUT
- CASH_IN
- DEBIT

Each transaction belongs to exactly one transaction type.

### Transactions and Fraud Predictions

One transaction can have many fraud predictions over time.

This allows the same transaction to be evaluated by:

- different machine-learning algorithms,
- different model versions,
- different thresholds.

Each fraud prediction belongs to exactly one transaction.

### Model Versions and Fraud Predictions

One model version can generate predictions for many transactions.

Each prediction must record which model version produced it.

This preserves model history and makes predictions auditable.

### Statistical Results

Statistical results do not always belong to one individual transaction.

They may describe:

- a transaction type,
- a customer group,
- a time window,
- a fraud category,
- the entire dataset.

Therefore, statistical results will support group-level scopes.

### Alerts

An alert may be created from a transaction and its fraud prediction.

One transaction may generate multiple alerts over time if it is re-evaluated or reviewed under different conditions.

## Normalization Strategy

The operational database will follow normalization principles.

### First Normal Form

Each column will store atomic values.

There will be no repeating groups or lists inside one column.

### Second Normal Form

Every non-key attribute will depend on the complete primary key.

Entities with separate identities will be stored in separate tables.

### Third Normal Form

Non-key attributes will depend only on the primary key and not on other non-key attributes.

For example, transaction type details will be stored in the transaction types table rather than repeated inside every transaction row.

## Analytical Denormalization

Strict normalization is useful for transactional integrity, but analytical and machine-learning workloads may require faster access.

Therefore, IntelliRisk may later include denormalized tables containing precomputed features such as:

- transaction count during the last 24 hours,
- average transaction amount,
- recent fraud rate,
- balance-change patterns,
- customer risk indicators.

These analytical tables will improve performance for machine-learning inference and dashboard queries.

## Initial Tables

### Accounts

Stores unique financial account identifiers.

Suggested fields:

- account_id
- external_account_id
- created_at

PaySim fields `nameOrig` and `nameDest` will be treated as external account identifiers.

They will not be treated as customer identifiers because one customer may own multiple accounts, and PaySim does not provide reliable account-ownership information.

A separate customer entity may be introduced in a later version if customer-account relationships become available.

### Transaction Types

Stores valid transaction categories.

Suggested fields:

- transaction_type_id
- type_name
- description

### Transactions

Stores the original financial transaction records.

Suggested fields:

- transaction_id
- step
- transaction_type_id
- amount
- origin_account_id
- destination_account_id
- origin_balance_before
- origin_balance_after
- destination_balance_before
- destination_balance_after
- actual_is_fraud
- source_flagged_fraud
- ingested_at

### Model Versions

Stores information about trained machine-learning models.

Suggested fields:

- model_version_id
- model_name
- version
- algorithm
- decision_threshold
- trained_at
- metrics

### Fraud Predictions

Stores transaction-level prediction results.

Suggested fields:

- prediction_id
- transaction_id
- model_version_id
- fraud_probability
- predicted_is_fraud
- created_at

### Statistical Results

Stores R-generated statistical findings.

Suggested fields:

- statistical_result_id
- analysis_name
- scope_type
- scope_value
- test_name
- sample_size
- test_statistic
- p_value
- effect_size
- confidence_lower
- confidence_upper
- result_payload
- generated_at

### Alerts

Stores alerts generated for potentially suspicious transactions.

Suggested fields:

- alert_id
- transaction_id
- prediction_id
- severity
- status
- reason
- created_at
- resolved_at

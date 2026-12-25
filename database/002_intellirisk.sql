-- IntelliRisk | PostgreSQL 14+
-- Apply once after database/schema.sql (accounts), in the same database.
-- For a fresh database use psql -X -v ON_ERROR_STOP=1 -1 with both files.

CREATE TABLE transaction_types (
    transaction_type_id SMALLSERIAL PRIMARY KEY,
    type_name VARCHAR(20) UNIQUE NOT NULL CHECK (btrim(type_name) <> ''),
    description TEXT NOT NULL
);

INSERT INTO transaction_types (type_name, description) VALUES
    ('PAYMENT', 'Payment to a merchant'),
    ('TRANSFER', 'Transfer between accounts'),
    ('CASH_OUT', 'Withdrawal of cash'),
    ('CASH_IN', 'Deposit of cash'),
    ('DEBIT', 'Debit from an account');

-- Preserve original file and row identity when sampling or retrying imports.
-- Use the same dataset key for all samples of a given source file.
CREATE TABLE transactions (
    transaction_id BIGSERIAL PRIMARY KEY,
    dataset_key TEXT NOT NULL CHECK (btrim(dataset_key) <> ''),
    source_row BIGINT NOT NULL CHECK (source_row > 0),
    step INTEGER NOT NULL CHECK (step > 0),
    transaction_type_id SMALLINT NOT NULL REFERENCES transaction_types,
    amount NUMERIC(20,2) NOT NULL CHECK (amount >= 0 AND amount <> 'NaN'::numeric),
    origin_account_id BIGINT NOT NULL REFERENCES accounts,
    destination_account_id BIGINT NOT NULL REFERENCES accounts,
    origin_balance_before NUMERIC(20,2),
    origin_balance_after NUMERIC(20,2),
    destination_balance_before NUMERIC(20,2),
    destination_balance_after NUMERIC(20,2),
    -- Ground truth and the simulator's own flag are separate from our predictions.
    actual_is_fraud BOOLEAN,
    source_flagged_fraud BOOLEAN,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (dataset_key, source_row)
);

CREATE INDEX transactions_origin_step ON transactions (origin_account_id, step);
CREATE INDEX transactions_destination_step ON transactions (destination_account_id, step);
CREATE INDEX transactions_step_type ON transactions (step, transaction_type_id);

CREATE TABLE model_versions (
    model_version_id BIGSERIAL PRIMARY KEY,
    model_name TEXT NOT NULL CHECK (btrim(model_name) <> ''),
    version TEXT NOT NULL CHECK (btrim(version) <> ''),
    algorithm TEXT NOT NULL CHECK (btrim(algorithm) <> ''),
    decision_threshold DOUBLE PRECISION NOT NULL CHECK (decision_threshold BETWEEN 0 AND 1),
    trained_at TIMESTAMPTZ NOT NULL,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (model_name, version)
);

-- Record the threshold actually applied so a later change cannot rewrite history.
CREATE TABLE fraud_predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    transaction_id BIGINT NOT NULL REFERENCES transactions,
    model_version_id BIGINT NOT NULL REFERENCES model_versions,
    fraud_probability DOUBLE PRECISION NOT NULL CHECK (fraud_probability BETWEEN 0 AND 1),
    threshold_used DOUBLE PRECISION NOT NULL CHECK (threshold_used BETWEEN 0 AND 1),
    predicted_is_fraud BOOLEAN GENERATED ALWAYS AS (fraud_probability >= threshold_used) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (transaction_id, prediction_id)
);
CREATE INDEX predictions_model_time ON fraud_predictions (model_version_id, created_at);

CREATE TABLE statistical_results (
    statistical_result_id BIGSERIAL PRIMARY KEY,
    analysis_name TEXT NOT NULL,
    scope_type TEXT NOT NULL,
    scope_value TEXT NOT NULL,
    test_name TEXT,
    sample_size BIGINT CHECK (sample_size >= 0),
    test_statistic DOUBLE PRECISION,
    p_value DOUBLE PRECISION CHECK (p_value BETWEEN 0 AND 1),
    effect_size DOUBLE PRECISION,
    confidence_lower DOUBLE PRECISION,
    confidence_upper DOUBLE PRECISION,
    result_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    generated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (confidence_lower <= confidence_upper)
);
CREATE INDEX results_scope_time ON statistical_results (scope_type, scope_value, generated_at);

CREATE TABLE alerts (
    alert_id BIGSERIAL PRIMARY KEY,
    transaction_id BIGINT NOT NULL REFERENCES transactions,
    prediction_id BIGINT,
    severity TEXT NOT NULL CHECK (severity IN ('LOW','MEDIUM','HIGH','CRITICAL')),
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN','IN_REVIEW','RESOLVED')),
    reason TEXT NOT NULL CHECK (btrim(reason) <> ''),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMPTZ,
    CHECK ((status = 'RESOLVED') = (resolved_at IS NOT NULL)),
    CHECK (resolved_at >= created_at),
    -- Rule-based alerts can omit prediction_id. Any supplied prediction must match.
    FOREIGN KEY (transaction_id, prediction_id)
        REFERENCES fraud_predictions (transaction_id, prediction_id)
);
CREATE INDEX alerts_status_time ON alerts (status, created_at);
CREATE INDEX alerts_transaction ON alerts (transaction_id, prediction_id);

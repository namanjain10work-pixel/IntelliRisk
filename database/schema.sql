CREATE TABLE accounts(
    account_id BIGSERIAL PRIMARY KEY,

    external_account_id VARCHAR(50)
        UNIQUE
        NOT NULL
        CHECK (TRIM(external_account_id) <> ''),

    created_at TIMESTAMPTZ
        NOT NULL
        DEFAULT CURRENT_TIMESTAMP
);
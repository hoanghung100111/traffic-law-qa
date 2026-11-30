CREATE TABLE IF NOT EXISTS chat_sessions (
    id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    title VARCHAR(120) NOT NULL,
    created_at VARCHAR(64) NOT NULL,
    updated_at VARCHAR(64) NOT NULL,
    UNIQUE (id, user_id)
);

CREATE TABLE IF NOT EXISTS chat_messages (
    sequence BIGSERIAL UNIQUE NOT NULL,
    id VARCHAR(64) PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL,
    user_id VARCHAR(255) NOT NULL,
    role VARCHAR(16) NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    citations JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at VARCHAR(64) NOT NULL,
    FOREIGN KEY (session_id, user_id) REFERENCES chat_sessions(id, user_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chat_sessions_owner_updated ON chat_sessions(user_id, updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS chat_messages_owner_session ON chat_messages(user_id, session_id, created_at DESC, sequence DESC);

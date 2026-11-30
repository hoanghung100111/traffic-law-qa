PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (id, user_id)
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    citations TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id, user_id) REFERENCES chat_sessions(id, user_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chat_sessions_owner_updated ON chat_sessions(user_id, updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS chat_messages_owner_session ON chat_messages(user_id, session_id, created_at);

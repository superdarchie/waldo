CREATE TABLE invites (
 id TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE, label TEXT NOT NULL DEFAULT '',
 created INTEGER NOT NULL, expires INTEGER NOT NULL, used_by TEXT, used_at INTEGER,
 revoked INTEGER NOT NULL DEFAULT 0
);
--> statement-breakpoint
CREATE TABLE members (
 user_id TEXT PRIMARY KEY, email TEXT NOT NULL DEFAULT '', joined INTEGER NOT NULL,
 invite TEXT NOT NULL UNIQUE
);
--> statement-breakpoint
ALTER TABLE requests ADD COLUMN requester TEXT;
--> statement-breakpoint
ALTER TABLE requests ADD COLUMN filed INTEGER NOT NULL DEFAULT 0;
--> statement-breakpoint
CREATE INDEX requests_requester ON requests(requester, filed);

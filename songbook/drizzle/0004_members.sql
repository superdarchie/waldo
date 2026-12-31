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
CREATE TABLE owner_account (id INTEGER PRIMARY KEY CHECK (id = 1), user_id TEXT NOT NULL);
--> statement-breakpoint
CREATE TABLE filings (requester TEXT NOT NULL, at INTEGER NOT NULL);
--> statement-breakpoint
CREATE INDEX filings_requester ON filings(requester, at);
--> statement-breakpoint
ALTER TABLE requests ADD COLUMN requester TEXT;
--> statement-breakpoint
ALTER TABLE requests ADD COLUMN retries INTEGER NOT NULL DEFAULT 0;
--> statement-breakpoint
ALTER TABLE requests ADD COLUMN cancelled INTEGER NOT NULL DEFAULT 0;
--> statement-breakpoint
ALTER TABLE requests ADD COLUMN upload_started INTEGER NOT NULL DEFAULT 0;
--> statement-breakpoint
ALTER TABLE requests ADD COLUMN dupkey TEXT;
--> statement-breakpoint
CREATE INDEX requests_dupkey ON requests(dupkey);
--> statement-breakpoint
CREATE INDEX requests_requester ON requests(requester, status);
--> statement-breakpoint
ALTER TABLE playtests ADD COLUMN filer TEXT;
--> statement-breakpoint
ALTER TABLE playtests ADD COLUMN at INTEGER NOT NULL DEFAULT 0;
--> statement-breakpoint
CREATE INDEX playtests_filer ON playtests(filer, at);

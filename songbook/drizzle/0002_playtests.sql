CREATE TABLE playtests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  song TEXT NOT NULL,
  at_s INTEGER NOT NULL,
  part TEXT NOT NULL,
  issue TEXT NOT NULL,
  revision TEXT NOT NULL
);
--> statement-breakpoint
CREATE INDEX playtests_song ON playtests(song, id);

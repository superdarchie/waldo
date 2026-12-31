CREATE TABLE song_media (
  token TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  requested INTEGER NOT NULL,
  ready INTEGER NOT NULL DEFAULT 0
);
--> statement-breakpoint
CREATE INDEX media_pending ON song_media(ready, kind, requested);

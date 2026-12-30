ALTER TABLE factory ADD COLUMN inventory TEXT NOT NULL DEFAULT '';
--> statement-breakpoint
ALTER TABLE requests ADD COLUMN approved_until INTEGER NOT NULL DEFAULT 0;

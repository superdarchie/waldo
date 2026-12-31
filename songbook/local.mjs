// In-memory equivalents of the Worker bindings for local tests and preview only.
import {DatabaseSync} from "node:sqlite";
import {readFileSync, readdirSync} from "node:fs";
// seed(db, file), if given, runs before each migration file (to test upgrading existing data).
export function local(seed) {
  const db = new DatabaseSync(":memory:"), files = new Map();
  for (const file of readdirSync("drizzle").filter(f=>f.endsWith(".sql")).sort()) {
    seed?.(db,file);
    db.exec(readFileSync("drizzle/"+file,"utf8"));
  }
  const env = {
    FACTORY_OWNER: "owner@example.test",
    DB:{
      prepare(sql) {
        const stmt=db.prepare(sql);
        let params=[];
        return {
          bind(...values){ params=values; return this; },
          run(){return {meta:stmt.run(...params)};},
          first(){return stmt.get(...params);},
          all(){return {results:stmt.all(...params)};}
        };
      },
      batch(entries){return entries.map(stmt=>stmt.run());}
    },
    BUCKET:{
      put(k,body,options){files.set(k,{body,json:()=>JSON.parse(body), ...options});},
      get(k){return files.get(k);},
      delete(keys){for (const k of keys) files.delete(k);}
    }
  };
  return env;
}

# Google Sheets setup (about 10 minutes, no coding)

You will type songs into a Google Sheet and the factory will pick them up. Until you finish
this guide the factory works from local files (`R:\queue.csv`, `R:\corpus\library.csv`) with
no Google account at all - you can skip this whole document if that is enough.

Google changes its console now and then; if a label differs slightly, look for the closest match.
(Wording below checked against Google's and gspread's docs in 2026.)

## 1. Create a Google Cloud project
1. Open <https://console.cloud.google.com/> and sign in with your Google account (accept the terms if asked).
2. Click the project picker at the top left (next to "Google Cloud"), then **New project**.
3. Name it `rb3-factory`, leave Organization/Location as is, click **Create**.
4. Make sure `rb3-factory` is now the selected project in the picker.

## 2. Enable the Google Sheets API
1. Open the menu (three lines, top left) > **APIs & Services** > **Library**
   (or type "Google Sheets API" in the top search box).
2. Click **Google Sheets API**, then **Enable**.

(The Drive API is not required.)

## 3. Create a service account and a JSON key
1. Menu > **IAM & Admin** > **Service Accounts**. Pick the `rb3-factory` project if asked.
2. Click **Create service account**.
3. Service account name: `rb3-factory-bot`. Click **Create and continue**. Skip the optional
   role and access steps (click **Continue**, then **Done**).
4. In the list, click the service account's **e-mail address** (looks like
   `rb3-factory-bot@rb3-factory-123456.iam.gserviceaccount.com`). Copy it - you need it in step 5.
5. Open the **Keys** tab > **Add key** > **Create new key** > choose **JSON** > **Create**.
   A `.json` file downloads. Google will not let you download it again.
   (If key creation is blocked with "Service account key creation is disabled", your Google
   Workspace organisation forbids it; use a personal Google account.)

## 4. Save the key where the factory expects it
1. Create the folder `R:\credentials` if it does not exist.
2. Move the downloaded file there and rename it to **`google_service_account.json`**, so the
   full path is `R:\credentials\google_service_account.json`.
   In `config.yaml` this is the relative path `credentials/google_service_account.json`
   (the default; relative paths are resolved from `R:\`).

> **The key file is a secret.** Anyone holding it can act as the service account. Never e-mail
> it, post it, upload it, or commit it to git (add `credentials/` to `.gitignore`). If it leaks,
> delete the key in the console (Service Accounts > your account > Keys) and make a new one.

## 5. Create the spreadsheet and share it
1. Open <https://sheets.google.com>, click **Blank spreadsheet**, name it `RB3 Factory`.
2. Click **Share** (top right). Paste the service account e-mail from step 3.4, set the role to
   **Editor**, untick "Notify people" if shown, click **Share** (or **Send**). If Google warns that
   the address is outside your organisation, choose to share anyway.
3. Copy the spreadsheet ID from the address bar: in
   `https://docs.google.com/spreadsheets/d/`**`1AbC...xyz`**`/edit` it is the long part between `/d/` and `/edit`.

## 6. Tell the factory
Copy `R:\config.example.yaml` to `R:\config.yaml` (if you have not already) and set:

```yaml
google_sheets:
  enabled: true
  spreadsheet_id: "PASTE_THE_ID_HERE"
  credentials_file: credentials/google_service_account.json
music_library:
  - C:/Users/you/Music          # folders holding audio files you own
```

## 7. Create the tabs and fill the library
```
R:\.venv\Scripts\python.exe -I -m rb3f sheets setup
R:\.venv\Scripts\python.exe -I -m rb3f sheets sync-library
```
`setup` creates the **Library** and **Request Queue** tabs (headers, frozen row, Status dropdown,
colours) and is safe to re-run to repair them. `sync-library` lists your PS3 songs.

If you see "Spreadsheet not found", the sheet was not shared with the service account e-mail or
the ID is wrong. If you see "Using local files ... instead of Google Sheets", read the reason in
that line (not enabled, empty ID, or the key file is missing).

## 8. Use it
- On **Request Queue** type a **Song Title** and **Artist** (leave Status empty or pick `Queued`).
  Optionally type a path or file name in **Audio File** to pick the file yourself, and set
  **Target Vocals**.
- The factory only builds from audio you own: it searches the `music_library` folders and
  `R:\input` (tags first, then file names). If nothing matches, Status becomes `Needs audio`
  and QA Summary says what was searched; drop the file in a folder and it is retried on the next poll.
- Run the worker: `R:\.venv\Scripts\python.exe -I -m rb3f sheets poll` (add `--once` for one pass,
  `--interval 60` to change the delay). `sheets queue` prints what is waiting.
- Set a row back to `Queued` to retry an `Error` or `QA Failed` row. Do not sort the Request Queue
  tab while the poller runs.

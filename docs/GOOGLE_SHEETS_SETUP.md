# Google Sheets setup (about 10 minutes, no coding)

You will type songs into a Google Sheet and the factory will pick them up. Until you finish
this guide the factory works from local files (`R:\queue.csv`, `R:\corpus\songbook.csv`) with
no Google account at all - you can skip this whole document if that is enough.

[Open Songbook on your phone](../README.md) from anywhere with no Google setup.
Install `.[songbook]` on the factory computer as described there before using these commands.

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

Only enable **Google Drive API** if you also want [imports from a shared folder](../README.md#optional-shared-google-drive).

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
colours). New columns are appended to the original layout. Use dedicated tabs with the standard
column order. Setup manages their headers, filters, validation and conditional formatting.
`sync-library` lists PS3 inventory and locally built packages.

If you see "Spreadsheet not found", the sheet was not shared with the service account e-mail or
the ID is wrong. If you see "Using local files ... instead of Google Sheets", read the reason in
that line (not enabled, empty ID, or the key file is missing).

## 8. Use the spreadsheet on your phone

Share the spreadsheet with your roommate as an Editor. In the Google Sheets app, open
**Request Queue** and add one row per song. Fill in **Song Title** and optionally **Artist** and leave
**Status** blank or set it to `Queued`. Add new rows at the bottom. Keep the rows in place
while a worker is running. Sort and filter **Library** freely between syncs.

- **Mode** defaults to Song. Choose Song + MP3 for an extra copy, or Media for MP3 extraction
  without lyrics or a chart. Enter an optional RB3 genre, a lead vocal gender and a maximum
  voice count. Auto lets Waldo choose.
- **Audio File** accepts an exact filename or a path inside a configured music folder or
  `input/`. Leave it empty to search by tags and filename. Put shared recordings in a synced
  music folder available to the computer. A missing file triggers **Needs audio**. The worker
  retries on the next pass. (An older sheet's **Studio reference** column is removed by `sheets setup`
  or the next worker start; the columns after it keep their data.)
- **QA Summary** reports progress and errors. Set **Status** back to Queued to retry a failed
  request after fixing the issue. **Built** means the package is ready for a separate installation.
  Leave **Cloud request** unchanged for rows submitted through the hosted site.
- In **Library**, filter **Harmony** by Yes, **Vocals** by count, or **Genre**, **Busiest**
  and **Solos** by name. Grouped numbers read guitar, bass, drums, keys, vocals.

Run one worker in the Waldo checkout. Start [connected Songbook](../README.md#connect-the-home-factory)
to import hosted requests into the configured queue. Requests entered directly in Sheets stay
in Sheets. For a local interface to the whole queue, use
`R:\.venv\Scripts\python.exe -I -m rb3f sheets serve --lan`. For Sheets alone, run `R:\.venv\Scripts\python.exe -I -m rb3f sheets poll`
(add `--once` for one pass). Check the terminal for **google** mode. When the computer is off,
requests in Sheets wait for it to start again.

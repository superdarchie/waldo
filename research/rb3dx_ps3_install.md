# RB3DX on PS3 (BLUS30463) - research report, 2026-12-29
Method: pages fetched via WebFetch (summarised by a small model, so wording is paraphrase). No binaries downloaded, so the CONTENTS OF THE ZIP/PKG WERE NOT INSPECTED. V = VERIFIED on cited page, U = UNVERIFIED/inferred.

## 1. Official install procedure
- V: Install page: https://rb3dx.milohax.org/install/ . PS3 prereqs: install over a vanilla Rock Band 3 (NTSC BLUS30463); CFW or HEN on firmware 4.89+; Rebug NOT supported; PKG/ISO copies of RB3 NOT supported - use folder (game-folder) copy. (Spanish page https://rb3dx.milohax.org/es/install/ agrees.)
- V steps: download from Downloads page -> extract the .zip -> copy the .pkg to root of FAT32 USB -> plug in far-right USB port -> XMB > Package Manager > Install Package Files > Standard -> install like any package. Play from disc or HDD backup. Page says nothing about title update, customs, or backups.
- V: Downloads page https://rb3dx.milohax.org/downloads/ lists PS3 "Main Download" (/thankyou/) and "Main + Custom Characters" (/thankyoucc/). No "No Updates" for PS3. The thank-you pages contain no direct URL (fetched, JS-triggered download).
- V (GitHub API https://api.github.com/repos/hmxmilohax/rock-band-3-deluxe/releases): release tag `nightly`, "Here as a backup for Nightly.link issues" (https://github.com/hmxmilohax/rock-band-3-deluxe/releases). Assets (rebuilt 2026-12-29):
  - https://github.com/hmxmilohax/rock-band-3-deluxe/releases/download/nightly/RB3DX-PS3.zip  (831,672,595 bytes ~793 MiB)
  - https://github.com/hmxmilohax/rock-band-3-deluxe/releases/download/nightly/RB3DX-PS3-CustomCharacters.zip (1,348,724,747 bytes ~1.26 GiB)
  - (RB3DX-Rockshelf*.zip are RPCS3 loose-file builds of out/ps3; RB3DX-YARG-Updates.zip is not for PS3.)
- V (build workflow https://raw.githubusercontent.com/hmxmilohax/rock-band-3-deluxe/develop/.github/workflows/build.yml): RB3DX-PS3.zip = zip of a single `*.pkg` built by RB3DXBuildPkgPS3.exe (`out/ps3 usa RB3DXNITE<SHA>`). CustomCharacters zip = the .pkg + "Please read before installing.txt" (EN/ES/PT) - READ IT (content not retrievable by me). Rockshelf artifacts = loose `out/ps3`.
- So: a .pkg is offered; no official loose-file FTP set for the retail PS3 build. Loose files exist only inside the Rockshelf zips (RPCS3 oriented) - U whether usable on real PS3.

### What the PKG contains / where it goes (derived from source, not from the actual .pkg) 
- V: PKG builder https://raw.githubusercontent.com/InvoxiPlayGames/RB3DXBuildPkgPS3/main/RB3DXBuildPkgPS3/Program.cs : package = GameData, title ID BLUS30463 (usa, ver 01.05) / BLES00986 (eur, ver 01.06), content ID `UP8802-BLUS30463_00-<16 chars>`; every file flagged Overwrites; paths mirror the input folder; `*.BIN`/`.self` are packed as SELF, others as EDAT; flags include EBOOT + CumulativePatch + RenameDirectory. Root PARAM.SFO only added if present in folder.
- V: repo https://api.github.com/repos/hmxmilohax/rock-band-3-deluxe/contents/platform/ps3?ref=develop : ICON0.PNG, ICON1.PAM, PARAM.SFO, PIC1.PNG, PS3LOGO.DAT + USRDIR/EBOOT.BIN (5,941,376 B) + USRDIR/band_s.self (5,940,176 B).
- V: configure_build.py (https://raw.githubusercontent.com/hmxmilohax/rock-band-3-deluxe/develop/dependencies/python/configure_build.py): ark is built as out/ps3/USRDIR/gen/patch_ps3_0.ark + patch_ps3.hdr (`arkhelper dir2ark -n patch_ps3`).
- Therefore (U, strong inference): PKG writes under /dev_hdd0/game/BLUS30463/ : PARAM.SFO, ICON0.PNG, ICON1.PAM, PIC1.PNG, PS3LOGO.DAT, USRDIR/EBOOT.BIN, USRDIR/band_s.self, USRDIR/gen/patch_ps3.hdr, USRDIR/gen/patch_ps3_0.ark. It OVERWRITES EBOOT.BIN, band_s.self, PARAM.SFO and any existing gen/patch_ps3.*; it should not touch other `gen` files (main_ps3*) or the custom folders - U (a PKG only writes files it contains). Exact list/hashes unverified; check the .pkg with a PKG viewer before FTP-ing anything.
- DX settings/config: V that DX settings can be lost on version downgrade (issue https://github.com/hmxmilohax/rock-band-3-deluxe/issues/951); no separate "dx config files" found.
- FTP alternative (U): extract the PKG with a PKG tool and FTP files to the paths above. Not documented officially. PKG install is the official route.

## 2. Prereqs / gotchas
- V: HEN or CFW, FW 4.89+; Rebug unsupported; disc folder-copy only (PKG/ISO unsupported) - install page above. "Base game must be on HDD": page says you can play from disc or HDD backup; the PKG installs over a game-data folder, so a folder copy of the game must exist (your case: installed to /dev_hdd0/game/BLUS30463).
- Title update: pkg builder stamps version 01.05 (USA)/01.06 (EUR) (Program.cs above) - V that DX targets 1.05 US; you already have 1.05. The install page does not state a TU requirement.
- Region: V Program.cs supports usa=BLUS30463 and eur=BLES00986 only; the official downloads page offers a single PS3 build and install page names only BLUS30463 - whether it works on BLES00986 is UNVERIFIED (the downloaded pkg was built with `usa`).
- Parental control: V (https://guides.milohax.org/en/rb3/ps3customs/troubleshoot/) default level 9 blocks "Unrated" customs (greyed out/crash); set Parental Control to Off in XMB.
- Song cache / permissions: NOT FOUND in any official doc I could open. Do not assume. Reload Songs exists in-game (V features page https://rb3dx.milohax.org/features/ - "Refresh Library" is stated for RPCS3). Deleting the song cache wipes offline scores (U, forum: https://rhythmgamingworld.com/forums/topic/managing-my-song-cache).
- Custom Characters build: huge (1.26 GiB zip) and has a "read before installing" note I could not read; use the plain build unless wanted.
- Open PS3 issues (all closed, no cause stated): #1167 crash after song load on HEN (https://github.com/hmxmilohax/rock-band-3-deluxe/issues/1167), #951 loading-screen crash with ~3,800 songs (/issues/951), #1478 crash scrolling song list with a Green Day pkg (/issues/1478), #1437 PS3 drums practice audio (/issues/1437, not read).
- Uninstall/revert: no official instructions (U). Back up BEFORE installing (FTP): USRDIR/EBOOT.BIN, USRDIR/band_s.self, PARAM.SFO (game root), ICON0.PNG, ICON1.PAM, PIC1.PNG, PS3LOGO.DAT, and the whole USRDIR/gen folder (esp. patch_ps3.hdr, patch_ps3_0.ark; also main_ps3*), plus /dev_hdd0/home/*/savedata or game save data for RB3 if wanted. Revert = restore those; also fine to re-apply TU 1.05 pkg.

## 3. Existing DLC and customs
- V: nothing in docs says customs must be moved. Customs live in per-pack folders under USRDIR (https://guides.milohax.org/en/rb3/ps3customs/merge/ ); the PS3 pkg ships only EBOOT/self/patch ark/art, so folders are untouched (U - consequence of pkg contents). No "move songs" step exists in the PS3 install docs (absence of evidence).
- V limits: features page: "over 4,000 songs on hardware, up to 32,000 on emulator"; technical limit stated 8,000 but unstable unless server disconnected and backgrounds off (https://rb3dx.milohax.org/features/). Vanilla limit forum claim ~3,000 (U: https://rhythmgamingworld.com/forums/topic/rb3-song-limit/). songs.dta size limit: not found.
- V: Merge guide: customs from DX-era Onyx need up-to-date RB3DX for "Folders (PS3)" and `.mid.edat` encryption option.
- DX settings relevant: Author Finder, library sources sorting, Refresh Library, song/track speed (features page).

## 4. How PS3 customs load
- V (https://guides.milohax.org/en/rb3/ps3customs/merge/ and /360tops3/): pack = folder in USRDIR (default name `O<id><SongName>`, or custom subfolder name). Inside: songs/songs.dta + per-song files (layout details of .milo_ps3/_keep.png_ps3 NOT stated on pages I read; U from knowledge).
- V: Onyx option "Encrypt .mid.edat": Deluxe users can DISABLE it - faster, YARG-compatible, but incompatible with Rock Band Blitz; "Decrypt MOGGs" also available for DX. So RB3DX accepts unencrypted .mid and decrypted moggs on PS3. Keep encryption on if publishing. Tying of edat to folder name/content ID/klic: NOT documented in pages I read (U).
- V: Merging: "each customs folder adds to the time RB3 takes to count your songs; put as many songs as possible into a pack". Screenshots: 94 packages before vs 48 after merging (https://guides.milohax.org/en/rb3/ps3customs/merge/). Folders(PS3) output can exceed 4 GB, faster than PKG. Keep original folders until the merged pack is verified, then delete originals. Check duplicates via Nautilus File Indexer: https://guides.milohax.org/en/rb3/ps3customs/duplicates/ .
- V: Song IDs: must be unique numerics, else scores wiped/hidden (troubleshoot page).

## 5. Authoring features
- V: Onyx "Author to DTA tag" -> DX displays author (merge page). Author Finder, song/track speed in 5% steps, selectable venues, autoplay modifier w/ watermark (features page). Other songs.dta fields (extra genres, fake-instrument handling, auto venues): NOT found. Troubleshoot page: `('version' 1)` with `('format' 10)` breaks venue animations; set version 30. "Report Song Location" exists in DX (referenced there).

## 6. End-of-song hang
- V: RB3DX issue #1517 (https://github.com/hmxmilohax/rock-band-3-deluxe/issues/1517) and Onyx issue #307 (https://github.com/mtolly/onyx/issues/307): Onyx PS3/RPCS3-folder export hangs ~5s before end, timer jitters, never reaches score. Maintainer: Onyx bug, not DX.
- V: Onyx release 20261111 (published 2026-11-12) note: "Fix bugged end page on Ogg Vorbis output, causing looping song end on RB PS3" (https://api.github.com/repos/mtolly/onyx/releases?per_page=5). => FIX: update Onyx to >=20261111 and RE-BUILD affected songs (existing packs stay broken, U). Release 20261011-1 fixed songs.dta encoding consistency in PS3 pkg/folder packs.
- V older cause: "Songs stuck looping at the end" - fix with Nautilus PS3 Converter > Tools > Batch fix looping songs, reinstall (troubleshoot page). Also: infinite loading = odd mogg encryption -> MOGG Inspector "Patch PS3 keymask" or Nautilus Batch Cryptor.
- Your existing onyx-built pkgs: if made before 2026-11-12 they may exhibit the hang (U inference).

## 7. RB3Enhanced / extras
- V: https://rb3e.rbenhanced.rocks lists Xbox 360 and Wii only; PS3 only mentioned for online (GoCentral). No PS3 RB3Enhanced. 
- V: YARG song updates zip is YARG-only; install page says it does not apply to PS3.
- Nothing else recommended for PS3 officially; "rb3_plus" not found (UNVERIFIED).

## Could not confirm
Contents of the PKG/zip; the Custom Characters warning text; whether pkg works on BLES00986; song cache/permission steps; official uninstall; edat/klic tie-in; songs.dta size limits; unlisted gitlab wiki (https://gitlab.com/rock-band-customs/playstation-customs/playstation-3/-/wikis/Basic-Guide-to-Adding-Customs/PS3/Rock-Band-3-Customs) returned only a table of contents of dubious value.

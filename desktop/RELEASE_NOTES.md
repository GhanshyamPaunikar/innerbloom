> **Already using 1.0.0? Copy your journal out before you install this version.** 1.0.0 kept your journal inside the app, so replacing the app deletes it. The steps are further down this page, under **Moving from 1.0.0**. It takes about two minutes, and you only do it once.
>
> **Already using 1.0.1?** Just replace the app. Your journal stays where it is.

## New in 1.0.2

- **Chat finds what people told you.** "What did Sam tell me?" could get "I don't see that in your entries" when your entry said it in your own words instead of quoting Sam.
- **Insights show more.** A 7-day average line, a year of writing days you can click through, and a ring of your feelings.
- **A tie is shown as a tie.** "Top emotion" no longer picks one feeling when several are just as common.
- **Dates are right in America.** Insights, People and the Memory map could show the day before.
- **Charts and numbers move gently into place**, and stay still if your computer is set to reduce motion.

## New in 1.0.1

- **Your journal is kept in your own folder**, where updates never touch it.
- **Chat answers from your own words.** It reads the entries themselves, knows what day it is, and tells you when something isn't in your entries instead of guessing.
- **Export saves a file.** In 1.0.0 it saved nothing and replaced the app with plain text.
- **Nothing you type gets lost while an entry is saving**, and pressing save twice no longer makes two copies.
- **Crisis help lines are corrected**, with India's free national line added.

## Download Innerbloom

Pick the file for your computer from **Assets** below:

| Your computer | File |
|---|---|
| Mac with Apple silicon (M1, M2, M3, M4 and later) | `Innerbloom-mac-apple-silicon.dmg` |
| Older Mac with an Intel chip | `Innerbloom-mac-intel.dmg` |
| Windows 10 or 11 | `Innerbloom-windows.zip` |

Not sure which Mac you have? Click the Apple menu, then **About This Mac**, and look at **Chip**.

### Install on a Mac

1. Open the `.dmg` file and drag **Innerbloom** into **Applications**.
2. Open Innerbloom from Applications. The first time, macOS says it can't check the app, because the app isn't registered with Apple yet. Click **Done**, then go to **System Settings → Privacy & Security**, scroll down and click **Open Anyway**. You only do this once.

### Install on Windows

1. Right-click the `.zip` file, choose **Extract All**, and extract it to a folder you'll keep (Documents is fine).
2. Open the folder and double-click **Innerbloom.exe**. If Windows shows "Windows protected your PC", click **More info**, then **Run anyway**. You only do this once.
3. Optional: right-click Innerbloom.exe and choose **Pin to Start**.

### Moving from 1.0.0

Do this first if you have written anything in 1.0.0.

**On a Mac**

1. Quit Innerbloom.
2. In Finder, open **Applications**, right-click **Innerbloom** and choose **Show Package Contents**. Open **Contents**, then **Frameworks**, and copy the **data** folder to your Desktop.
3. Install this version, open it once, then quit it.
4. In Finder, choose **Go → Go to Folder**, type `~/Library/Application Support/Innerbloom` and press Return. Copy everything from the **data** folder on your Desktop into it.

**On Windows**

1. Close Innerbloom.
2. Open the folder you extracted 1.0.0 to, then **_internal**, and copy the **data** folder to your Desktop.
3. Extract this version to a new folder, open it once, then close it.
4. Press **Windows + R**, type `%APPDATA%\Innerbloom` and press Enter. Copy everything from the **data** folder on your Desktop into it.

Open Innerbloom and check that your entries are there before you delete anything.

### First start

Innerbloom walks you through two steps:

1. **Get Ollama**, the free program that runs the AI privately on your computer.
2. **Download the AI**: about 7 GB in all, one time only.

Then you can start writing. Everything stays on your computer, and nothing you write is sent anywhere.

**Works best with** 8 GB of memory or more and 10 GB of free disk space.

Your journal is saved in your own user folder, not inside the app, so updating Innerbloom never touches it:
- Mac: `~/Library/Application Support/Innerbloom`
- Windows: `%APPDATA%\Innerbloom`

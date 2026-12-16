
from pathlib import Path
import zipfile
import os

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "GoogLeNet_Submission"
FINAL_ZIP = ROOT / "GoogLeNet_Submission.zip"
TEMP_ZIP = ROOT / "GoogLeNet_Submission_temp.zip"

if not PACKAGE.exists():
    raise FileNotFoundError("Submission folder not found.")

if TEMP_ZIP.exists():
    TEMP_ZIP.unlink()

print("Creating complete submission ZIP...")

try:
    with zipfile.ZipFile(
        TEMP_ZIP,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6
    ) as archive:

        for file in PACKAGE.rglob("*"):
            if file.is_file():
                archive.write(
                    file,
                    file.relative_to(PACKAGE.parent)
                )

    with zipfile.ZipFile(TEMP_ZIP, "r") as archive:
        bad_file = archive.testzip()
        if bad_file:
            raise RuntimeError(f"ZIP verification failed: {bad_file}")

    os.replace(TEMP_ZIP, FINAL_ZIP)

    print("\nFINAL ZIP CREATED AND VERIFIED!")
    print("Path:", FINAL_ZIP)
    print("Size (GB):", round(FINAL_ZIP.stat().st_size / 1e9, 2))

except Exception:
    if TEMP_ZIP.exists():
        TEMP_ZIP.unlink()
    raise

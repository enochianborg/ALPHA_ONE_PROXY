import os
import shutil
import subprocess
import sys

# --- CONFIGURATION ---
MAIN_SCRIPT = "Brigid.py"
MAIN_EXE_NAME = "Brigid"
MAIN_NOCONSOLE = False  # Set to False while testing if you need to see console errors
MAIN_COLLECT_ALL = ["faster_whisper", "ctranslate2"]
MAIN_HIDDEN_IMPORTS = []  # Add any other missing module names here (without .py)

PROXY_SCRIPT = "ALPHA_ONE_PROXY.py"
PROXY_EXE_NAME = "ALPHA_ONE_PROXY"
PROXY_NOCONSOLE = False  # Keeps the console open for proxy logs
PROXY_COLLECT_ALL = []
PROXY_HIDDEN_IMPORTS = []

CLEANUP_PYINSTALLER_TEMP = True  # Only removes build/ and *.spec (never .py or media files)
# ---------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def compile_script(script_name, exe_name, noconsole=False, collect_all=None, hidden_imports=None):
    script_path = os.path.join(BASE_DIR, script_name)
    if not os.path.exists(script_path):
        print(f"[ERROR] Could not find: {script_path}")
        return False

    print(f"\n--- Building {exe_name}.exe from {script_name} ---")
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--name",
        exe_name,
        "--distpath",
        BASE_DIR,  # Outputs the .exe directly next to your .py files
        "--workpath",
        os.path.join(BASE_DIR, "build"),
        "--specpath",
        BASE_DIR,
    ]

    if noconsole:
        cmd.append("--noconsole")

    if collect_all:
        for pkg in collect_all:
            cmd.extend(["--collect-all", pkg])

    if hidden_imports:
        for mod in hidden_imports:
            cmd.extend(["--hidden-import", mod])

    cmd.append(script_path)

    result = subprocess.run(cmd, cwd=BASE_DIR)
    if result.returncode != 0:
        print(f"[ERROR] Build failed for {exe_name}.exe")
        return False

    print(f"[OK] Created: {os.path.join(BASE_DIR, exe_name + '.exe')}")
    return True


def cleanup_temp(exe_names):
    build_dir = os.path.join(BASE_DIR, "build")
    if os.path.isdir(build_dir):
        shutil.rmtree(build_dir, ignore_errors=True)
        print("Removed temporary folder: build/")

    for name in exe_names:
        spec_file = os.path.join(BASE_DIR, f"{name}.spec")
        if os.path.isfile(spec_file):
            os.remove(spec_file)
            print(f"Removed temporary file: {name}.spec")


def main():
    ok_main = compile_script(
        MAIN_SCRIPT,
        MAIN_EXE_NAME,
        noconsole=MAIN_NOCONSOLE,
        collect_all=MAIN_COLLECT_ALL,
        hidden_imports=MAIN_HIDDEN_IMPORTS,
    )
    ok_proxy = compile_script(
        PROXY_SCRIPT,
        PROXY_EXE_NAME,
        noconsole=PROXY_NOCONSOLE,
        collect_all=PROXY_COLLECT_ALL,
        hidden_imports=PROXY_HIDDEN_IMPORTS,
    )

    if CLEANUP_PYINSTALLER_TEMP:
        print("\n--- Cleaning up PyInstaller temp artifacts ---")
        cleanup_temp([MAIN_EXE_NAME, PROXY_EXE_NAME])

    if ok_main and ok_proxy:
        print("\nDone! Brigid.exe and ALPHA_ONE_PROXY.exe are ready next to your source files.")
    else:
        print("\nFinished with errors. Check the output above.")


if __name__ == "__main__":
    main()

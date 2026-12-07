import subprocess

for word in ["नमस्ते", "भारत", "आपको"]:
    r = subprocess.run(
        ["espeak-ng", "-v", "hi", "-x", word],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    print("Word:", word)
    print("Return code:", r.returncode)
    print("STDOUT:", repr(r.stdout))
    print("STDERR:", repr(r.stderr))

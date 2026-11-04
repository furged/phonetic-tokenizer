"""Collision rate on the 114 spelling groups: Festvox (Festival CMU phone set) vs eSpeak G2P.

Measured at the phone-sequence level (before BPE), because data/processed/train.txt is
needed to train the BPE merges and isn't in the repo. A group 'collides' if all its
spelling variants map to the identical phone sequence.
"""
import sys
sys.path.insert(0, '.')
import csv, re, subprocess
from pathlib import Path
from experiments.collision_rate import read_groups

GROUPS_PATH = Path("data/raw/spelling_variants.csv")
OUT_PATH = Path("results/tables/collision_festvox.csv")
DETAIL_PATH = Path("results/tables/collision_festvox_detail.csv")


def festvox_phones(words, keep_stress=False):
    """Word -> list of Festvox (CMU/Festival) phones via lex.lookup (lexicon, else LTS rules)."""
    script = "(voice_kal_diphone)\n" + "\n".join(f'(print (lex.lookup "{w}"))' for w in words)
    out = subprocess.run(["festival", "--pipe"], input=script, capture_output=True, text=True).stdout
    result = {}
    for line in out.splitlines():
        m = re.match(r'\("([^"]+)" \S+ (.*)\)$', line.strip())
        if not m:
            continue
        word, body = m.group(1), m.group(2)
        phones = []
        for syl, stress in re.findall(r'\(\(([^)]*)\) (\d)\)', body):
            phones += syl.split() + ([f"#{stress}"] if keep_stress else [])
        result[word] = phones
    return result


def main():
    from tokenizer.phonetic_g2p import espeak_phonemes
    groups = read_groups(GROUPS_PATH)
    words = sorted({v.lower() for g in groups for v in g})
    fv = festvox_phones(words)
    fv_s = festvox_phones(words, keep_stress=True)
    missing = [w for w in words if w not in fv]
    assert not missing, f"Festival gave no output for: {missing[:10]}"

    systems = {
        "Raw spelling": lambda w: tuple(w),
        "eSpeak": lambda w: tuple(espeak_phonemes(w)),
        "Festvox (no stress)": lambda w: tuple(fv[w]),
        "Festvox (with stress)": lambda w: tuple(fv_s[w]),
    }
    n = len(groups)
    rows, detail = [], []
    for name, f in systems.items():
        hits = 0
        for g in groups:
            ok = len({f(v.lower()) for v in g}) == 1
            hits += ok
            if name.startswith(("eSpeak", "Festvox (no")):
                detail.append((name, " | ".join(g), ok, " | ".join(" ".join(f(v.lower())) for v in g)))
        rows.append((name, n, hits, f"{hits/n:.3f}"))
        print(f"{name:24s} {hits}/{n} = {hits/n:.3f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["G2P", "Groups", "Colliding groups", "Collision rate"])
        w.writerows(rows)
    with open(DETAIL_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["G2P", "variants", "collides", "phones_per_variant"])
        w.writerows(detail)
    # overlap
    e = {d[1] for d in detail if d[0] == "eSpeak" and d[2]}
    f_ = {d[1] for d in detail if d[0].startswith("Festvox") and d[2]}
    print(f"Both collide: {len(e & f_)}, eSpeak only: {len(e - f_)}, Festvox only: {len(f_ - e)}")


if __name__ == "__main__":
    main()
"""Download the public data files used in Project 2.

Run from the project2 folder: python3 scripts/download_data.py

The data is not stored in Git (some of it comes from the BNC and Reuters).
Each repository is pinned to one commit, so everyone gets the same files.
"""
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

# (folder in data/raw, GitHub repository, pinned commit, files to download)
SOURCES = [
    (
        # Li et al. 2020: the English benchmarks in one JSON format.
        "twm",
        "haonan-li/TWM-metonymy-resolution",
        "08fd6d6aabfed7f2d205dc1b7cae7994f75f48cd",
        [
            "data/relocar_train.json",
            "data/relocar_test.json",
            "data/semeval_train.json",
            "data/semeval_test.json",
            "data/conll_train.json",
            "data/conll_test.json",
            "data/gwn_train.json",
            "data/gwn_test.json",
        ],
    ),
    (
        # Gritta et al. 2017: original SemEval and ReLocaR files.
        "gritta",
        "milangritta/Minimalist-Location-Metonymy-Resolution",
        "9abb2a36609761f0f8cd22f449dd5271c76c5dbe",
        [
            "data/SemEval.train.xml",
            "data/SemEval.test.xml",
            "data/SemEval.relabelled.xml",
            "ReLocaR_XML/ReLocaR_Train.xml",
            "ReLocaR_XML/ReLocaR_Test.xml",
        ],
    ),
    (
        # HIPE-2022 release of the hipe2020 data: historical English newspapers
        # (no training split in English).
        "hipe2020_en",
        "hipe-eval/HIPE-2022-data",
        "147f5bc3c7fb7e5c6b024a9ffd6503cd019fb9ea",
        [
            "data/v2.1/hipe2020/en/HIPE-2022-v2.1-hipe2020-dev-en.tsv",
            "data/v2.1/hipe2020/en/HIPE-2022-v2.1-hipe2020-test-en.tsv",
        ],
    ),
] + [
    (
        # The same release in French and German, with training splits (11.8 MB).
        f"hipe2020_{language}",
        "hipe-eval/HIPE-2022-data",
        "147f5bc3c7fb7e5c6b024a9ffd6503cd019fb9ea",
        [
            f"data/v2.1/hipe2020/{language}/HIPE-2022-v2.1-hipe2020-{split}-{language}.tsv"
            for split in ["train", "dev", "test"]
        ],
    )
    for language in ["fr", "de"]
]


def main():
    for folder, repository, commit, files in SOURCES:
        target = RAW / folder
        target.mkdir(parents=True, exist_ok=True)
        for path in files:
            destination = target / Path(path).name
            if destination.exists():
                print("already there:", destination.name)
                continue
            url = f"https://raw.githubusercontent.com/{repository}/{commit}/{path}"
            urllib.request.urlretrieve(url, destination)
            size = destination.stat().st_size / 1e6
            print(f"downloaded {folder}/{destination.name} ({size:.2f} MB)")


if __name__ == "__main__":
    main()

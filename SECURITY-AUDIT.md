# Security audit

26 November 2026. The initial release review covered implementation commit `3b2cb6a53cca7137d75a797dd82aa46dbb82ccc4`. The repository runs offline after installation. The command reads a local CSV and prints JSON. It has no credential lookup, network client, wallet, order submission or API configuration.

| Check | Result |
| --- | --- |
| Git history and exported source tree | Gitleaks 8.30.1 found zero secrets. The scan ran with redaction and included archive decoding for the exported tree. |
| Exact-match credential check | An independent offline comparison of release blobs and decompressed model arrays against eligible local credential values found zero matches. Values stayed in memory and scan output recorded only counts. |
| Published files | Reviewed the Git file list. It contains source, tests, documentation, three figures and the numeric model. The model archive contains 18 weight arrays and two scaler arrays. The figures contain no private account data or embedded report metadata beyond the plotting software name. |
| Model loading | The loader checks SHA-256 before reading the archive and uses `allow_pickle=False`. It checks exact array names, shapes, finite float32 values and positive scaler standard deviations. A test confirmed that the loader rejects a mismatched checksum. |
| Runtime dependency | NumPy `2.5.3` is the only runtime package. The requirements file pins 11 published CPython 3.13 wheel hashes. A clean Windows CPython 3.13 install used `--no-deps --require-hashes --only-binary=:all:`. The installed NumPy wheel declared zero `Requires-Dist` entries and `pip check` passed. |
| Dependency advisories | PyPI, OSV and the GitHub Advisory Database returned zero published advisories matching NumPy `2.5.3` on the audit date. |
| Runtime tests | Four focused tests passed in the clean environment. Both CLI commands ran on synthetic candles. A separate replay matched all 190,800 archived forecast directions. |

The audit records checks on this release and the listed package version as of the audit date. Review a fresh scan when either changes. [Gitleaks](https://github.com/gitleaks/gitleaks), [PyPI package metadata](https://pypi.org/pypi/numpy/2.5.3/json), [OSV](https://osv.dev/), [GitHub advisory query](https://api.github.com/advisories?ecosystem=pip&affects=numpy%402.5.3)

## Reproduce the public checks

From the repository root, with Gitleaks 8.30.1 and CPython 3.13 available, run the following in a POSIX shell. The commands scan all fetched refs and a fresh export of the current commit.

```sh
set -eu
gitleaks git --log-opts=--all --redact=100 --no-banner .
scan_dir=$(mktemp -d)
git archive --format=tar --output="$scan_dir/release.tar" HEAD
mkdir "$scan_dir/tree"
tar -xf "$scan_dir/release.tar" -C "$scan_dir/tree"
gitleaks dir --redact=100 --no-banner --max-archive-depth=2 --max-decode-depth=2 "$scan_dir/tree"

python -m venv "$scan_dir/venv"
"$scan_dir/venv/bin/python" -m pip install --index-url https://pypi.org/simple --no-deps --require-hashes --only-binary=:all: -r requirements.txt
"$scan_dir/venv/bin/python" -m pip check
"$scan_dir/venv/bin/python" -c 'from importlib.metadata import requires; assert not requires("numpy")'
"$scan_dir/venv/bin/python" -B -m unittest discover -s tests -v
rm -rf -- "$scan_dir"
```

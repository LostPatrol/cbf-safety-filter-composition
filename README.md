# Stability under Composition of CBF Safety Filters

Research by LostPatrol.

Stability can change when several control barrier function (CBF) constraints are imposed together. This work studies when the stability of small subfamilies guarantees the stability of the full filter.

The analysis studies an $n-1$ stability order in a gradient-matched radial class and a candidate general construction with no finite order, where each proper subfamily is exponentially stabilizing on its own safe domain while the full filter admits a periodic orbit. A second line of work studies higher-order filters and stable deadlock. The package reproduces exact local checks and selected ideal-model integrations. The general theorems await independent audit. The integrations provide finite-time numerical evidence, and the package includes no hardware certification.

[Research question and original references](SOURCES.md)

## Reproduce

Use Python 3.13. The numerical script generates CSV, plots and run metadata under the local results directory. Its sampled checks and numerical integrations have their own finite-time scope.

```powershell
python -m pip install -r requirements.txt
python code/verify_exact.py
python code/reproduce.py
```

## Citation and evidence

The symbolic suite passed. The numerical run completed 140 QP comparisons with maximum norm difference $7.443\times10^{-14}$ and reproduced the finite-time subset and periodic examples.

Use the immutable release and [CITATION.cff](CITATION.cff) to cite this snapshot. Original materials in this repository are available under the [MIT License](LICENSE). Source excerpts in [SOURCES.md](SOURCES.md) retain their original attribution.

[research-commitment.sha256](research-commitment.sha256) records the SHA-256 digest of a retained research manifest. The manifest contains one UTF-8 LF-terminated entry per selected file, with its SHA-256 and relative path separated by two spaces. To verify a later disclosure, compare the supplied manifest's hash with this release, then hash each supplied file and compare it with its manifest entry. A match links the disclosed bytes to the digest recorded at release.

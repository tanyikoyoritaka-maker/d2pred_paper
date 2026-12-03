D2Pred Final Source Package
Engineering Applications of Artificial Intelligence (EAAI)

Frozen release
D2Pred-EAAI-local-polished-2026-12-03-source-r18
The r18 manuscript uses the latest locally polished source files and was compiled on 3 December 2026. The previous r17 release is preserved separately.

Industrial experimental release strict_two_stage_v1
Public benchmark release public_release_v2_20261112

ACSim, ACAll and ACCom are separately fitted AC evaluations. ACAll covers
the 33 eligible devices from the two groups. The authorised DI trajectory
characterisation, trial-membership evidence and independent industrial
metrics are in industrial_evidence/. Main Table 2 reports 15 scalar-DI methods across the three AC evaluations.
The companion archive records all six fitted Track B scalar controls. Table 10 reports the native-input PRONOSTIA comparison. The previous pooled-reporting
analyses are retained as historical replay records in device_rmse_audit/.

Build environment
Tectonic 0.17.0, XeTeX engine, LaTeX2e 2021-11-15 patch level 1,
and Tectonic default TeX bundle v33. The bundle may download standard TeX
packages and fonts on first use. This package provides the Elsevier
elsarticle class 3.3 (2020-11-20) and elsarticle-harv.bst. Tectonic
runs BibTeX 0.99d on ref.bib within each document build.

Build from the extracted package root with fresh output directories

    export SOURCE_DATE_EPOCH=1795132800
    mkdir -p build-output/main build-output/supplement
    tectonic -X compile -Z search-path=font_support --keep-logs --keep-intermediates --outdir build-output/main main.tex
    tectonic -X compile -Z search-path=font_support --keep-logs --keep-intermediates --outdir build-output/supplement supplementary_materials.tex

For each bibliography-bearing document, Tectonic runs XeTeX, BibTeX,
and XeTeX again until citations and references resolve, then calls
xdvipdfmx to produce the PDF. The release uses automatic reference convergence. Reviewers can compile
the manuscript and supplement from their respective entry points.

Directory structure
  main.tex, main.pdf                  Anonymous EAAI manuscript
  font_support/                      Licensed Latin Modern and Computer Modern font files
  supplementary_materials.tex/pdf  Supplementary material
  ref.bib, elsarticle.cls, *.bst       Bibliography, class, and style
  sections/                          Included LaTeX sections
  table_1_literature_evidence.md       Sources and evidence for Table 1
  fig/                               Final PDF artwork
  figure_source/                     Frozen plot data and case-study plot script
  experimental_protocol/             Device-wise fold assignments
  device_rmse_audit/                 Device-level results and paired statistics
  calibration_audit/                 Interval reconstruction summaries and script
  computational_measurements/         Timing records and replay script
  track_b/                           Comparator training scripts and run evidence
  industrial_evidence/               Separate industrial results and DI statistics
  source_package_manifest.json        Release provenance and per-file hashes
  SHA256SUMS                         SHA-256 verification list

Figures 1–4 follow the main manuscript order. new_figure.pdf aliases the
current Figure_1.pdf for compatibility. The decomposition comparison and the
relative-RMSE figure appear as Supplementary Figures S1 and S2. Figure S2 compares the independently fitted industrial sensitivities. The current
IMS diagnostic is in sections/diagnostic_supplement.tex.

Checksum verification
Run sha256sum -c SHA256SUMS from the extracted package root before building.
SHA256SUMS covers every delivered file except the checksum list itself.
Keep build outputs in a separate directory so supplied PDFs stay verifiable.

Companion software
PDF compilation uses the TeX toolchain above. The frozen figure and audit
environment used Python 3.11.15, NumPy 1.26.4, pandas 2.2.3,
SciPy 1.13.1 and Matplotlib 3.8.4. The manuscript and timing protocol record
PyTorch 2.6.0+cu124, CUDA 12.4, and statsmodels 0.14.4 where applicable.
Rebuild Figure S1 with python figure_source/plot_decomposition.py.
Rebuild Figure S2 with python figure_source/plot_sensitivity.py. The experimental replay utilities
require the corresponding frozen experiment archives. Industrial replays
begin with authorised scalar DI. See track_b/README.md for the new fits,
upstream author-code commit and result replay instructions.

Current local version status
This package contains the corrected local r18 TeX sources and freshly compiled PDFs.
The public source repository is https://github.com/tanyikoyoritaka-maker/d2pred_paper.
The title page and reviewer reply are supplied separately. The GitHub URL identifies
its owner and is not an anonymous reviewer link.

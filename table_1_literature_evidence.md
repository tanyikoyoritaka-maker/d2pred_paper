# Table 1 evidence

Checked on 20 November 2026. Table 1 compares documented methodological features and evaluation protocols.

| Study | Materials checked | Evidence used in Table 1 | Details still open |
|---|---|---|---|
| Wang et al. (2025) | Publisher and Crossref bibliographic records | The indexed title identifies the IGBT application, trend-residual decomposition, gate-aware GRU and quantile regression. | Input timing, dataset origin, device split, change-point and token procedures, interval construction and code availability. [DOI](https://doi.org/10.1016/j.mejo.2025.106852) |
| Arunan et al. (2024) | Complete author manuscript | Sections III-A and III-C describe CVA and online monitoring of past lags with sustained control-limit breaches. Sections III-B and IV-B describe onset-informed labelling and standardisation, 50-cycle sensor windows, a three-layer LSTM and point forecasts. Section IV and its tables report separately assigned train and truncated test engines across FD001-FD004. Section IV-B1 gives the 130-cycle cap for standard test snapshots. | The past-lag result is scoped to online monitoring. A public implementation link could not be confirmed. [Author manuscript](https://arxiv.org/abs/2401.04351) · [DOI](https://doi.org/10.1016/j.conengprac.2023.105840) |
| Al Rashid et al. (2026) | Publisher abstract as indexed and bibliographic records | Normalised Euclidean distance characterises change-point severity, which guides LSTM specialisation. The abstract identifies C-MAPSS. | Prefix constraints, decomposition and token procedures, exact benchmark subsets, split design, uncertainty treatment, additional validation and code availability. [DOI](https://doi.org/10.1016/j.ress.2025.112018) |
| Li et al. (2024) | IEEE abstract as indexed and bibliographic records | DSFormer uses sensor- and time-dimension attention and a temporal convolutional network in the encoder. Decoder feature decomposition extracts trend features. The reported benchmark subsets are C-MAPSS FD001-FD003. | Prefix constraints, change-point and token procedures, split design, uncertainty treatment, additional validation and code availability. [DOI](https://doi.org/10.1109/JIOT.2024.3376706) |

NASA provides the C-MAPSS simulation data. This establishes availability of the benchmark dataset. Each paper's implementation availability remains a separate question. [NASA dataset record](https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data)

The D2Pred column follows the manuscript and frozen experimental records. The evaluation uses 33 industrial contactors and separate device-wise evaluations on three public bearing benchmarks. The experimental archive contains authorised AC DI and downstream code. Anonymous access to the companion repository is pending.

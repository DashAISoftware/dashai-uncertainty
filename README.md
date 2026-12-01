# Uncertainty for DashAI

dashai-uncertainty tells DashAI users how far to trust a model's probabilities and predictions. It adds Brier score and expected calibration error metrics, a calibration curve report, and split conformal reports that show prediction sets for classifiers and prediction intervals for regressors.

## Included components

| Component | Kind | Display name | Tasks | Library |
| --- | --- | --- | --- | --- |
| `BrierScore` | Metric | BrierScore | Tabular, text and image classification | NumPy |
| `ExpectedCalibrationError` | Metric | ExpectedCalibrationError | Tabular, text and image classification | NumPy |
| `CalibrationCurve` | Report | Calibration Curve | Tabular, text and image classification | scikit-learn |
| `ConformalPredictionSets` | Report | Conformal Prediction Sets | Tabular, text and image classification | crepes |
| `ConformalIntervals` | Report | Conformal Intervals | Regression | crepes |

What each component computes:

- `BrierScore`: mean squared difference between the predicted class probabilities and the one hot true class. Binary problems score the positive class (0 to 1, half the multiclass sum), multiclass problems sum over classes (0 to 2), as `sklearn.metrics.brier_score_loss` with `scale_by_half="auto"`. Lower is better and it can be the goal metric of a hyperparameter search.
- `ExpectedCalibrationError`: the top class probability of every row goes into one of 15 equal width bins, and the gap between mean confidence and accuracy in each bin is averaged, weighted by the rows in the bin (Guo et al. 2017). 0 is perfectly calibrated. It cannot be the goal metric of a search: a model that always predicts the class priors scores near 0 while being useless.
- `CalibrationCurve`: a reliability diagram (the positive class for binary problems; the top label plus one curve per class for multiclass problems), a histogram of the probabilities on its horizontal axis, and a table with the expected and maximum calibration error over the report's bins, the Brier score and the row count.
- `ConformalPredictionSets`: shuffles the partition, calibrates a split conformal classifier on one part with the score 1 minus the probability of the true class (Sadinle et al. 2019), and predicts sets of classes on the rest. It shows coverage, mean set size and the share of single class and empty sets at the chosen confidence, and a curve of coverage and set size for confidence levels from 0.5 to 0.99.
- `ConformalIntervals`: the same split with absolute residuals as scores, giving intervals of equal width around every prediction. It shows coverage and interval width at the chosen confidence, the evaluation rows with their intervals against the truth, and a curve of coverage and width for confidence levels from 0.5 to 0.99.

A report is computed once for every partition the run exposes (validation, test or folds), and the conformal reports split each partition again into calibration and evaluation rows. The coverage guarantee of split conformal prediction holds only when rows are exchangeable, so it does not apply to time ordered data.

## Requirements

- DashAI 0.11.0 or newer.
- Runs on the CPU on the predictions of a finished run; nothing is downloaded. The install adds only crepes (about 40 KB), since NumPy, scikit-learn and Plotly ship with DashAI.
- `CalibrationCurve` and `ConformalPredictionSets` need class probabilities, which every DashAI classifier returns. `CalibrationCurve` skips a partition that holds a single class.
- The conformal reports need at least 10 calibration rows and 10 evaluation rows in a partition. `ConformalIntervals` also needs enough calibration rows for the chosen confidence: with n calibration rows the highest usable confidence is 1 minus 1 / (n + 1), for example 19 rows for 0.95.

## Installation

Install the plugin from the Plugins page in DashAI, or install it into the Python environment that runs DashAI and restart DashAI:

```
pip install dashai-uncertainty
```

## References

The BibTeX entries are copied from the source named for each one; dashes and quotes are written in ASCII.

1. Glenn W. Brier. Verification of forecasts expressed in terms of probability. Monthly Weather Review 78(1), pages 1 to 3, 1950. [doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2](https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2). The Brier score. BibTeX from doi.org.

```bibtex
@article{BRIER_1950, title={VERIFICATION OF FORECASTS EXPRESSED IN TERMS OF PROBABILITY}, volume={78}, ISSN={1520-0493}, url={http://dx.doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2}, DOI={10.1175/1520-0493(1950)078<0001:vofeit>2.0.co;2}, number={1}, journal={Monthly Weather Review}, publisher={American Meteorological Society}, author={BRIER, GLENN W.}, year={1950}, month=Jan, pages={1--3} }
```

2. Mahdi Pakdaman Naeini, Gregory Cooper and Milos Hauskrecht. Obtaining Well Calibrated Probabilities Using Bayesian Binning. Proceedings of the AAAI Conference on Artificial Intelligence 29(1), 2015. [doi:10.1609/aaai.v29i1.9602](https://doi.org/10.1609/aaai.v29i1.9602). Defines the expected and maximum calibration error. BibTeX from doi.org.

```bibtex
@article{Pakdaman_Naeini_2015, title={Obtaining Well Calibrated Probabilities Using Bayesian Binning}, volume={29}, ISSN={2159-5399}, url={http://dx.doi.org/10.1609/aaai.v29i1.9602}, DOI={10.1609/aaai.v29i1.9602}, number={1}, journal={Proceedings of the AAAI Conference on Artificial Intelligence}, publisher={Association for the Advancement of Artificial Intelligence (AAAI)}, author={Pakdaman Naeini, Mahdi and Cooper, Gregory and Hauskrecht, Milos}, year={2015}, month=Feb }
```

3. Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Q. Weinberger. On Calibration of Modern Neural Networks. In Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR volume 70, pages 1321 to 1330, 2017. [PMLR](https://proceedings.mlr.press/v70/guo17a.html). The top label, equal width bin estimator of the expected calibration error. BibTeX from the PMLR page, without its abstract.

```bibtex
@InProceedings{pmlr-v70-guo17a,
  title = 	 {On Calibration of Modern Neural Networks},
  author =       {Chuan Guo and Geoff Pleiss and Yu Sun and Kilian Q. Weinberger},
  booktitle = 	 {Proceedings of the 34th International Conference on Machine Learning},
  pages = 	 {1321--1330},
  year = 	 {2017},
  editor = 	 {Precup, Doina and Teh, Yee Whye},
  volume = 	 {70},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {06--11 Aug},
  publisher =    {PMLR},
  pdf = 	 {http://proceedings.mlr.press/v70/guo17a/guo17a.pdf},
  url = 	 {https://proceedings.mlr.press/v70/guo17a.html}
}
```

4. Alexandru Niculescu-Mizil and Rich Caruana. Predicting good probabilities with supervised learning. In Proceedings of the 22nd International Conference on Machine Learning (ICML), pages 625 to 632, 2005. [doi:10.1145/1102351.1102430](https://doi.org/10.1145/1102351.1102430). Reliability diagrams. BibTeX from doi.org.

```bibtex
@inproceedings{Niculescu_Mizil_2005, series={ICML '05}, title={Predicting good probabilities with supervised learning}, url={http://dx.doi.org/10.1145/1102351.1102430}, DOI={10.1145/1102351.1102430}, booktitle={Proceedings of the 22nd international conference on Machine learning  - ICML '05}, publisher={ACM Press}, author={Niculescu-Mizil, Alexandru and Caruana, Rich}, year={2005}, pages={625--632}, collection={ICML '05} }
```

5. Vladimir Vovk, Alexander Gammerman and Glenn Shafer. Algorithmic Learning in a Random World. Second edition, Springer, 2022. [doi:10.1007/978-3-031-06649-8](https://doi.org/10.1007/978-3-031-06649-8). Conformal prediction. BibTeX from doi.org.

```bibtex
@book{Vovk_2022, title={Algorithmic Learning in a Random World}, ISBN={9783031066498}, url={http://dx.doi.org/10.1007/978-3-031-06649-8}, DOI={10.1007/978-3-031-06649-8}, publisher={Springer International Publishing}, author={Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn}, year={2022} }
```

6. Harris Papadopoulos, Kostas Proedrou, Volodya Vovk and Alex Gammerman. Inductive Confidence Machines for Regression. In Machine Learning: ECML 2002, pages 345 to 356, Springer, 2002. [doi:10.1007/3-540-36755-1_29](https://doi.org/10.1007/3-540-36755-1_29). Split (inductive) conformal prediction. BibTeX from doi.org.

```bibtex
@inbook{Papadopoulos_2002, title={Inductive Confidence Machines for Regression}, ISBN={9783540367550}, ISSN={0302-9743}, url={http://dx.doi.org/10.1007/3-540-36755-1_29}, DOI={10.1007/3-540-36755-1_29}, booktitle={Machine Learning: ECML 2002}, publisher={Springer Berlin Heidelberg}, author={Papadopoulos, Harris and Proedrou, Kostas and Vovk, Volodya and Gammerman, Alex}, year={2002}, pages={345--356} }
```

7. Jing Lei, Max G'Sell, Alessandro Rinaldo, Ryan J. Tibshirani and Larry Wasserman. Distribution-Free Predictive Inference for Regression. Journal of the American Statistical Association 113(523), pages 1094 to 1111, 2018. [doi:10.1080/01621459.2017.1307116](https://doi.org/10.1080/01621459.2017.1307116). Split conformal intervals and their coverage. BibTeX from doi.org.

```bibtex
@article{Lei_2018, title={Distribution-Free Predictive Inference for Regression}, volume={113}, ISSN={1537-274X}, url={http://dx.doi.org/10.1080/01621459.2017.1307116}, DOI={10.1080/01621459.2017.1307116}, number={523}, journal={Journal of the American Statistical Association}, publisher={Informa UK Limited}, author={Lei, Jing and G'Sell, Max and Rinaldo, Alessandro and Tibshirani, Ryan J. and Wasserman, Larry}, year={2018}, month=June, pages={1094--1111} }
```

8. Mauricio Sadinle, Jing Lei and Larry Wasserman. Least Ambiguous Set-Valued Classifiers With Bounded Error Levels. Journal of the American Statistical Association 114(525), pages 223 to 234, 2019 (online 2018). [doi:10.1080/01621459.2017.1395341](https://doi.org/10.1080/01621459.2017.1395341). The score 1 minus the probability of the true class used for the prediction sets. BibTeX from doi.org.

```bibtex
@article{Sadinle_2018, title={Least Ambiguous Set-Valued Classifiers With Bounded Error Levels}, volume={114}, ISSN={1537-274X}, url={http://dx.doi.org/10.1080/01621459.2017.1395341}, DOI={10.1080/01621459.2017.1395341}, number={525}, journal={Journal of the American Statistical Association}, publisher={Informa UK Limited}, author={Sadinle, Mauricio and Lei, Jing and Wasserman, Larry}, year={2018}, month=June, pages={223--234} }
```

9. Anastasios N. Angelopoulos and Stephen Bates. Conformal Prediction: A Gentle Introduction. Foundations and Trends in Machine Learning 16(4), pages 494 to 591, 2023. [doi:10.1561/2200000101](https://doi.org/10.1561/2200000101). An introduction to split conformal prediction. BibTeX from doi.org.

```bibtex
@article{Angelopoulos_2023, title={Conformal Prediction: A Gentle Introduction}, volume={16}, ISSN={1935-8245}, url={http://dx.doi.org/10.1561/2200000101}, DOI={10.1561/2200000101}, number={4}, journal={Foundations and Trends{\textregistered} in Machine Learning}, publisher={Emerald}, author={Angelopoulos, Anastasios N. and Bates, Stephen}, year={2023}, month=Mar, pages={494--591} }
```

10. Henrik Boström. Conformal Prediction in Python with crepes. In Proceedings of the Thirteenth Symposium on Conformal and Probabilistic Prediction with Applications, PMLR volume 230, pages 236 to 249, 2024. [PMLR](https://proceedings.mlr.press/v230/bostrom24a.html). Also: crepes: a Python Package for Generating Conformal Regressors and Predictive Systems. In Proceedings of the Eleventh Symposium on Conformal and Probabilistic Prediction with Applications, PMLR volume 179, pages 24 to 41, 2022. [PMLR](https://proceedings.mlr.press/v179/bostrom22a.html). Code: [github.com/henrikbostrom/crepes](https://github.com/henrikbostrom/crepes). The library behind both conformal reports. BibTeX from the PMLR pages, without their abstracts.

```bibtex
@InProceedings{pmlr-v230-bostrom24a,
  title = 	 {Conformal Prediction in Python with crepes},
  author =       {Bostr\"{o}m, Henrik},
  booktitle = 	 {Proceedings of the Thirteenth Symposium on Conformal and Probabilistic Prediction with Applications},
  pages = 	 {236--249},
  year = 	 {2024},
  editor = 	 {Vantini, Simone and Fontana, Matteo and Solari, Aldo and Boström, Henrik and Carlsson, Lars},
  volume = 	 {230},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {09--11 Sep},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v230/main/assets/bostrom24a/bostrom24a.pdf},
  url = 	 {https://proceedings.mlr.press/v230/bostrom24a.html}
}

@InProceedings{pmlr-v179-bostrom22a,
  title = 	 {crepes: a Python Package for Generating Conformal Regressors and Predictive Systems},
  author =       {Bostr\"{o}m, Henrik},
  booktitle = 	 {Proceedings of the Eleventh Symposium on Conformal and Probabilistic Prediction with Applications},
  pages = 	 {24--41},
  year = 	 {2022},
  editor = 	 {Johansson, Ulf and Boström, Henrik and An Nguyen, Khuong and Luo, Zhiyuan and Carlsson, Lars},
  volume = 	 {179},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {24--26 Aug},
  publisher =    {PMLR},
  pdf = 	 {https://proceedings.mlr.press/v179/bostrom22a/bostrom22a.pdf},
  url = 	 {https://proceedings.mlr.press/v179/bostrom22a.html}
}
```

11. Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort and others. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12(85), pages 2825 to 2830, 2011. [JMLR](https://jmlr.org/papers/v12/pedregosa11a.html). `calibration_curve`, which bins the reliability diagram. BibTeX from the JMLR page.

```bibtex
@article{JMLR:v12:pedregosa11a,
  author  = {Fabian Pedregosa and Ga{{\"e}}l Varoquaux and Alexandre Gramfort and Vincent Michel and Bertrand Thirion and Olivier Grisel and Mathieu Blondel and Peter Prettenhofer and Ron Weiss and Vincent Dubourg and Jake Vanderplas and Alexandre Passos and David Cournapeau and Matthieu Brucher and Matthieu Perrot and {{\'E}}douard Duchesnay},
  title   = {Scikit-learn: Machine Learning in Python},
  journal = {Journal of Machine Learning Research},
  year    = {2011},
  volume  = {12},
  number  = {85},
  pages   = {2825--2830},
  url     = {http://jmlr.org/papers/v12/pedregosa11a.html}
}
```

## Parameters

### BrierScore

No parameters. DashAI metrics are not configurable.

### ExpectedCalibrationError

No parameters. It always uses 15 equal width bins; `CalibrationCurve` reports the same error over a configurable binning.

### CalibrationCurve

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `n_bins` | integer | 5 | 2 to 50 | Number of bins the predicted probabilities are grouped into. |
| `strategy` | choice | `uniform` | `uniform`, `quantile` | How the bins are cut: uniform gives bins of equal width, quantile gives bins that hold the same number of rows. |

### ConformalPredictionSets

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `confidence` | float | 0.95 | between 0 and 1, exclusive | Share of evaluation rows whose true value should fall inside the prediction. |
| `calibration_fraction` | float | 0.5 | 0.1 to 0.9 | Share of the partition's rows used to calibrate; the rest is used to measure coverage. |
| `random_state` | integer | 0 | at least 0 | Seed of the shuffle that splits the rows. |

### ConformalIntervals

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `confidence` | float | 0.95 | between 0 and 1, exclusive | Share of evaluation rows whose true value should fall inside the prediction. |
| `calibration_fraction` | float | 0.5 | 0.1 to 0.9 | Share of the partition's rows used to calibrate; the rest is used to measure coverage. |
| `random_state` | integer | 0 | at least 0 | Seed of the shuffle that splits the rows. |

## Development

Run the tests and build the package from the plugin repository in its own virtual environment, never in DashAI's (Windows commands shown):

```
uv venv --python 3.12
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[test]"
.venv\Scripts\python -m pytest -q
uv build
```

## License

The plugin code is released under the MIT license, see LICENSE.

The dependencies whose license differs from MIT:

- [crepes](https://github.com/henrikbostrom/crepes): BSD 3 Clause license.
- [scikit-learn](https://github.com/scikit-learn/scikit-learn): BSD 3 Clause license.
- [NumPy](https://github.com/numpy/numpy): BSD 3 Clause license; its wheels also bundle code under the 0BSD, MIT, Zlib and CC0 1.0 licenses.

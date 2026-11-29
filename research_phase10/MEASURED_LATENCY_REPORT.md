# Measured sequential latency

Use NVIDIA RTX PRO 4500 Blackwell, PyTorch 2.11.0+cu128 and CUDA 12.8, native-input JPEG decode, batch 1 and BF16. Per budget, warm each model 20 times. Randomize per-image policy order and image order in each repeat. Each policy has three repeats on both 120-image panels. Include decode, normalization, transfer, first model, CPU-synchronized probabilities, route computation, conditional Swin, fusion and final prediction. These times measure the operational classification path before optional human inspection. The natural panel resamples the exposed development roster according to nominal pattern/class shares from eligible real training images. It is a prevalence proxy.

| Budget | Panel | Policy | Measurements | Second model invoked | Mean ms | Median | P95 | P99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10000 | balanced | Mobile/entropy/20/replace | 360 | 20.8% | 10.078 | 7.693 | 19.437 | 20.679 |
| 10000 | balanced | R18/ensemble | 360 | 100.0% | 14.722 | 14.543 | 16.182 | 17.132 |
| 10000 | balanced | Mobile/ensemble | 360 | 100.0% | 19.189 | 18.928 | 21.224 | 22.424 |
| 10000 | balanced | Mobile | 360 | 0.0% | 7.714 | 7.590 | 8.588 | 9.195 |
| 10000 | balanced | R18/entropy/30/replace | 360 | 28.3% | 6.557 | 3.340 | 15.204 | 16.042 |
| 10000 | balanced | R18/entropy/20/replace | 360 | 19.2% | 5.504 | 3.310 | 14.970 | 15.589 |
| 10000 | balanced | R18 | 360 | 0.0% | 3.308 | 3.243 | 3.774 | 4.222 |
| 10000 | balanced | Swin | 360 | 0.0% | 12.246 | 12.060 | 13.277 | 14.617 |
| 10000 | balanced | Mobile/entropy/30/replace | 360 | 29.2% | 11.082 | 7.835 | 19.616 | 20.865 |
| 10000 | natural_proxy | Mobile/ensemble | 360 | 100.0% | 18.972 | 18.831 | 20.642 | 21.333 |
| 10000 | natural_proxy | R18/ensemble | 360 | 100.0% | 14.520 | 14.388 | 15.598 | 16.246 |
| 10000 | natural_proxy | R18/entropy/30/replace | 360 | 45.8% | 8.468 | 3.681 | 15.154 | 15.906 |
| 10000 | natural_proxy | Mobile/entropy/20/replace | 360 | 40.0% | 12.238 | 7.960 | 20.000 | 21.592 |
| 10000 | natural_proxy | R18/entropy/20/replace | 360 | 31.7% | 6.874 | 3.327 | 15.105 | 15.954 |
| 10000 | natural_proxy | Mobile/entropy/30/replace | 360 | 51.7% | 13.543 | 18.182 | 20.084 | 20.912 |
| 10000 | natural_proxy | R18 | 360 | 0.0% | 3.269 | 3.223 | 3.658 | 3.928 |
| 10000 | natural_proxy | Mobile | 360 | 0.0% | 7.668 | 7.540 | 8.541 | 8.983 |
| 10000 | natural_proxy | Swin | 360 | 0.0% | 12.131 | 11.977 | 13.038 | 13.878 |
| 50000 | balanced | R18/ensemble | 360 | 100.0% | 16.768 | 14.986 | 27.655 | 31.498 |
| 50000 | balanced | Mobile/entropy/30/replace | 360 | 25.8% | 12.036 | 8.121 | 23.820 | 32.789 |
| 50000 | balanced | R18/entropy/20/replace | 360 | 20.0% | 6.265 | 3.330 | 16.444 | 27.921 |
| 50000 | balanced | Swin | 360 | 0.0% | 13.903 | 12.332 | 22.490 | 26.147 |
| 50000 | balanced | R18/entropy/30/replace | 360 | 27.5% | 7.258 | 3.396 | 20.306 | 27.631 |
| 50000 | balanced | Mobile/ensemble | 360 | 100.0% | 21.955 | 19.621 | 32.987 | 41.823 |
| 50000 | balanced | R18 | 360 | 0.0% | 3.767 | 3.272 | 6.965 | 7.100 |
| 50000 | balanced | Mobile | 360 | 0.0% | 8.909 | 7.811 | 15.603 | 17.319 |
| 50000 | balanced | Mobile/entropy/20/replace | 360 | 17.5% | 11.228 | 7.974 | 23.363 | 34.417 |
| 50000 | natural_proxy | Mobile/entropy/30/replace | 360 | 62.5% | 14.917 | 18.516 | 20.481 | 21.645 |
| 50000 | natural_proxy | R18 | 360 | 0.0% | 3.311 | 3.245 | 3.769 | 4.375 |
| 50000 | natural_proxy | Mobile/entropy/20/replace | 360 | 45.0% | 12.869 | 8.333 | 19.782 | 21.013 |
| 50000 | natural_proxy | Mobile | 360 | 0.0% | 7.767 | 7.593 | 8.723 | 10.475 |
| 50000 | natural_proxy | Swin | 360 | 0.0% | 12.219 | 12.009 | 13.378 | 14.924 |
| 50000 | natural_proxy | R18/ensemble | 360 | 100.0% | 14.743 | 14.568 | 15.896 | 17.261 |
| 50000 | natural_proxy | R18/entropy/20/replace | 360 | 51.7% | 9.203 | 13.933 | 15.503 | 16.085 |
| 50000 | natural_proxy | Mobile/ensemble | 360 | 100.0% | 19.084 | 18.884 | 20.453 | 21.752 |
| 50000 | natural_proxy | R18/entropy/30/replace | 360 | 60.8% | 10.249 | 14.259 | 15.335 | 16.648 |
| 100000 | balanced | Mobile/entropy/30/replace | 360 | 30.8% | 11.280 | 7.843 | 19.823 | 21.182 |
| 100000 | balanced | R18/ensemble | 360 | 100.0% | 14.683 | 14.535 | 15.939 | 17.142 |
| 100000 | balanced | Mobile/ensemble | 360 | 100.0% | 19.010 | 18.821 | 20.379 | 22.519 |
| 100000 | balanced | Mobile | 360 | 0.0% | 7.698 | 7.593 | 8.458 | 9.017 |
| 100000 | balanced | Swin | 360 | 0.0% | 12.159 | 12.018 | 13.243 | 14.139 |
| 100000 | balanced | R18/entropy/30/replace | 360 | 22.5% | 5.853 | 3.285 | 14.867 | 15.336 |
| 100000 | balanced | R18 | 360 | 0.0% | 3.260 | 3.231 | 3.569 | 3.855 |
| 100000 | balanced | R18/entropy/20/replace | 360 | 14.2% | 4.948 | 3.298 | 14.823 | 15.886 |
| 100000 | balanced | Mobile/entropy/20/replace | 360 | 19.2% | 9.848 | 7.648 | 19.316 | 20.447 |
| 100000 | natural_proxy | Mobile | 360 | 0.0% | 7.670 | 7.535 | 8.479 | 9.074 |
| 100000 | natural_proxy | Mobile/entropy/20/replace | 360 | 47.5% | 13.046 | 8.584 | 19.739 | 20.830 |
| 100000 | natural_proxy | R18/entropy/20/replace | 360 | 39.2% | 7.715 | 3.425 | 15.132 | 16.062 |
| 100000 | natural_proxy | R18/ensemble | 360 | 100.0% | 14.636 | 14.483 | 15.815 | 16.916 |
| 100000 | natural_proxy | Mobile/entropy/30/replace | 360 | 63.3% | 14.881 | 18.379 | 20.147 | 22.072 |
| 100000 | natural_proxy | R18 | 360 | 0.0% | 3.276 | 3.231 | 3.600 | 4.115 |
| 100000 | natural_proxy | Mobile/ensemble | 360 | 100.0% | 18.956 | 18.836 | 20.291 | 21.289 |
| 100000 | natural_proxy | R18/entropy/30/replace | 360 | 51.7% | 9.198 | 13.893 | 15.429 | 16.385 |
| 100000 | natural_proxy | Swin | 360 | 0.0% | 12.121 | 11.985 | 13.191 | 14.175 |
| full | balanced | Mobile | 360 | 0.0% | 7.718 | 7.546 | 8.579 | 10.239 |
| full | balanced | Mobile/entropy/30/replace | 360 | 27.5% | 10.819 | 7.776 | 19.455 | 20.896 |
| full | balanced | R18/entropy/20/mean | 360 | 16.7% | 5.210 | 3.288 | 14.777 | 15.574 |
| full | balanced | R18/ensemble | 360 | 100.0% | 14.675 | 14.524 | 15.994 | 17.056 |
| full | balanced | R18/entropy/20/weighted | 360 | 16.7% | 5.215 | 3.298 | 14.866 | 15.937 |
| full | balanced | R18 | 360 | 0.0% | 3.321 | 3.237 | 3.758 | 4.474 |
| full | balanced | Mobile/ensemble | 360 | 100.0% | 19.130 | 18.834 | 20.731 | 24.470 |
| full | balanced | Mobile/entropy/20/replace | 360 | 18.3% | 9.800 | 7.670 | 19.432 | 20.625 |
| full | balanced | Swin | 360 | 0.0% | 12.207 | 12.074 | 13.288 | 14.242 |
| full | balanced | R18/entropy/30/replace | 360 | 27.5% | 6.458 | 3.308 | 15.083 | 17.636 |
| full | balanced | R18/entropy/20/replace | 360 | 16.7% | 5.237 | 3.289 | 14.955 | 16.042 |
| full | natural_proxy | Mobile | 360 | 0.0% | 7.720 | 7.603 | 8.482 | 9.054 |
| full | natural_proxy | Mobile/ensemble | 360 | 100.0% | 19.168 | 18.992 | 20.800 | 22.088 |
| full | natural_proxy | R18 | 360 | 0.0% | 3.278 | 3.234 | 3.673 | 4.025 |
| full | natural_proxy | R18/entropy/20/replace | 360 | 33.3% | 7.108 | 3.372 | 15.274 | 16.159 |
| full | natural_proxy | Mobile/entropy/30/replace | 360 | 51.7% | 13.669 | 18.215 | 20.040 | 21.145 |
| full | natural_proxy | R18/entropy/20/mean | 360 | 33.3% | 7.123 | 3.375 | 15.286 | 16.121 |
| full | natural_proxy | R18/entropy/20/weighted | 360 | 33.3% | 7.121 | 3.353 | 15.130 | 16.680 |
| full | natural_proxy | Mobile/entropy/20/replace | 360 | 42.5% | 12.545 | 8.116 | 19.629 | 21.290 |
| full | natural_proxy | R18/entropy/30/replace | 360 | 46.7% | 8.622 | 3.581 | 15.258 | 16.687 |
| full | natural_proxy | Swin | 360 | 0.0% | 12.223 | 12.087 | 13.474 | 14.811 |
| full | natural_proxy | R18/ensemble | 360 | 100.0% | 14.693 | 14.502 | 15.912 | 16.968 |

The host used Intel64 Family 6 Model 173 Stepping 1, GenuineIntel with Windows-11-10.0.26200-SP0 and Python 3.12.10. Maximum CUDA allocation was 193.3 MiB with all three models resident. The parameter counts are R18 11,178,051, Mobile 4,205,875, Swin 27,521,661. These are workstation-specific batch-1 measurements. Tail latency includes the sequential second-stage cost. No independent acquisition or deployment workload was observed.

[Full-data timing versus F1](figures/full_latency_pareto.png) · [Per-image timings](results/timing_trials.csv)

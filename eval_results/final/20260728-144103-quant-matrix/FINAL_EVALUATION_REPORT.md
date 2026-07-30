# Final Evaluation Report

Run ID: `20260728-144103-quant-matrix`

## Inputs

- Business: `eval_results/business/20260728-144103-quant-matrix/business_model_comparison.json`
- General: `eval_results/general/20260728-144103-quant-matrix/general_model_comparison.json`
- Performance: `eval_results/performance/20260728-144103-quant-matrix/performance_model_comparison.json`

## Business Tool Calling

| Model | Exact | Tool | Args | JSON Valid | Ignore Limit | Non-tool False Call | Sec/Sample | Tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma4-e2b-toolcall-r16:f16 | 0.4772 | 0.8589 | 0.5864 | 0.9820 | 0.6362 | 0.2273 | 2.250 | 25.5 |
| gemma4-e2b-toolcall-r16:q8_0 | 0.4761 | 0.8617 | 0.5906 | 0.9806 | 0.6404 | 0.2364 | 1.698 | 38.1 |
| gemma4-e2b-toolcall-r16:q5_k_m | 0.4973 | 0.8741 | 0.6196 | 0.9779 | 0.6680 | 0.2182 | 1.720 | 40.0 |
| gemma4-e2b-toolcall-r16:q4_k_m | 0.4051 | 0.8728 | 0.4924 | 0.9585 | 0.5491 | 0.1409 | 1.604 | 43.3 |
| gemma4-e2b-toolcall-r16:q4_0 | 0.2545 | 0.8160 | 0.3306 | 0.9336 | 0.4080 | 0.2545 | 1.563 | 45.8 |
| gemma4-e2b-toolcall-r16:q3_k_m | 0.1463 | 0.5284 | 0.1867 | 0.5740 | 0.2379 | 0.1273 | 1.707 | 38.2 |
| gemma4-e2b-toolcall-r16:q3_k_s | 0.0053 | 0.0124 | 0.0069 | 0.0152 | 0.0069 | 0.0000 | 0.947 | 40.3 |
| gemma4-e2b-toolcall-r16:q2_k | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 5.198 | 41.8 |
| gemma4-e2b-it-base:q4_0 | 0.0000 | 0.2144 | 0.0000 | 0.2531 | 0.0028 | 0.0000 | 0.675 | 62.7 |

## General Capability

| Model | Mode | Hard Rule Pass | Non-tool False Call | Business JSON Leak | Reference Coverage |
|---|---|---:|---:|---:|---:|
| gemma4-e2b-toolcall-r16:f16 | plain | 0.5675 | 0.0000 | 0.0000 | 0.2344 |
| gemma4-e2b-toolcall-r16:f16 | schema | 0.6300 | 0.1025 | 0.1475 | 0.2896 |
| gemma4-e2b-toolcall-r16:q8_0 | plain | 0.5650 | 0.0000 | 0.0000 | 0.2400 |
| gemma4-e2b-toolcall-r16:q8_0 | schema | 0.6275 | 0.1000 | 0.1450 | 0.2848 |
| gemma4-e2b-toolcall-r16:q5_k_m | plain | 0.5475 | 0.0000 | 0.0000 | 0.2232 |
| gemma4-e2b-toolcall-r16:q5_k_m | schema | 0.6300 | 0.0950 | 0.1400 | 0.2792 |
| gemma4-e2b-toolcall-r16:q4_k_m | plain | 0.6425 | 0.0000 | 0.0000 | 0.2792 |
| gemma4-e2b-toolcall-r16:q4_k_m | schema | 0.6275 | 0.1475 | 0.1825 | 0.3008 |
| gemma4-e2b-toolcall-r16:q4_0 | plain | 0.4250 | 0.0000 | 0.0000 | 0.1576 |
| gemma4-e2b-toolcall-r16:q4_0 | schema | 0.4975 | 0.1775 | 0.1950 | 0.1688 |
| gemma4-e2b-toolcall-r16:q3_k_m | plain | 0.6050 | 0.0000 | 0.0000 | 0.2096 |
| gemma4-e2b-toolcall-r16:q3_k_m | schema | 0.3050 | 0.0375 | 0.2575 | 0.0904 |
| gemma4-e2b-toolcall-r16:q3_k_s | plain | 0.5050 | 0.0000 | 0.0000 | 0.2048 |
| gemma4-e2b-toolcall-r16:q3_k_s | schema | 0.3250 | 0.0075 | 0.0875 | 0.0344 |
| gemma4-e2b-toolcall-r16:q2_k | plain | 0.4200 | 0.0000 | 0.0000 | 0.0048 |
| gemma4-e2b-toolcall-r16:q2_k | schema | 0.4200 | 0.0000 | 0.0200 | 0.0064 |
| gemma4-e2b-it-base:q4_0 | plain | 0.6750 | 0.0000 | 0.0000 | 0.3248 |
| gemma4-e2b-it-base:q4_0 | schema | 0.6125 | 0.0025 | 0.1025 | 0.2704 |

## Performance

| Model | Size GB | Cold Load p50 | TTFT p50 | Sec/Sample | Tok/s | Error Rate |
|---|---:|---:|---:|---:|---:|---:|
| gemma4-e2b-toolcall-r16:f16 | 9.274 | 2.269 | 0.438 | 4.566 | 29.1 | 0.0000 |
| gemma4-e2b-toolcall-r16:q8_0 | 4.947 | 1.765 | 0.413 | 3.235 | 42.5 | 0.0000 |
| gemma4-e2b-toolcall-r16:q5_k_m | 3.617 | 1.800 | 0.420 | 3.115 | 44.5 | 0.0000 |
| gemma4-e2b-toolcall-r16:q4_k_m | 3.416 | 1.821 | 0.393 | 5.548 | 49.7 | 0.0000 |
| gemma4-e2b-toolcall-r16:q4_0 | 3.350 | 1.795 | 0.388 | 0.429 | 75.7 | 0.0000 |
| gemma4-e2b-toolcall-r16:q3_k_m | 3.192 | 1.809 | 0.398 | 2.124 | 44.7 | 0.0000 |
| gemma4-e2b-toolcall-r16:q3_k_s | 3.102 | 1.764 | 0.000 | 0.393 | 1000000.0 | 0.0000 |
| gemma4-e2b-toolcall-r16:q2_k | 2.981 | 0.000 | 0.416 | 5.540 | 49.8 | 0.0000 |
| gemma4-e2b-it-base:q4_0 | 3.350 | 1.806 | 0.384 | 3.171 | 53.9 | 0.0000 |

## Reading Notes

- Business and general capability are separate tracks. Do not average them into one score.
- Base models are useful for general capability comparison, but they are not expected to know the private tool-call JSON contract.
- If Base F16 or Base Q4_K_M are absent in Ollama, create them first and rerun the same commands for a fair matrix.

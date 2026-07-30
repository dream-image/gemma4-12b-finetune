# Supplemental Evaluation Conclusion

This supplement answers the remaining practical question: among the usable fine-tuned quantized models, which one should be recommended for deployment after considering quality stability, latency, and response length.

## What Was Added

1. Added bootstrap 95% confidence intervals for the main business metrics on the full 943-row test set.
2. Added average input and output token counts for each candidate model, so latency differences can be interpreted with response length controlled.
3. Focused the comparison on deployable fine-tuned candidates: F16, Q8_0, Q5_K_M, Q4_K_M, Q4_0, and Q3_K_M.

## Main Finding

`gemma4-e2b-toolcall-r16:q5_k_m` is the best current deployment candidate.

It has the strongest overall business quality:

- exact match: 0.4973, 95% CI [0.4666, 0.5281]
- ignore-limit match: 0.6680, 95% CI [0.6362, 0.7026]
- tool name accuracy: 0.8741, 95% CI [0.8506, 0.8990]
- argument accuracy: 0.6196, 95% CI [0.5864, 0.6542]
- category accuracy: 0.9652, 95% CI [0.9391, 0.9870]
- business latency: 1.720 seconds/sample
- file size: about 3.62 GB

Compared with F16, Q5_K_M is much smaller and faster while not showing a meaningful quality loss in this evaluation. Compared with Q8_0, Q5_K_M is smaller and has slightly better point estimates on exact match, ignore-limit match, tool accuracy, and argument accuracy.

## Why Not Q4_K_M

`q4_k_m` is a reasonable fallback when size or latency matters more than extraction quality, but it drops the most important business metric:

- Q5_K_M argument accuracy: 0.6196
- Q4_K_M argument accuracy: 0.4924

For this project, tool name alone is not enough. The model must also produce correct arguments, especially category and other structured fields. Q4_K_M keeps tool routing relatively high, but loses too much on full argument correctness.

## Why Not Lower Quantization

`q4_0`, `q3_k_m`, `q3_k_s`, and `q2_k` should not be recommended for production deployment.

Their quality drops sharply, especially exact match, argument accuracy, and valid JSON stability. The lower file size does not compensate for the business risk.

## Token Length Check

Average input tokens are almost identical across candidates, around 201 to 202 tokens. Average output tokens are also close, around 39 to 43 tokens.

This means the speed comparison is fair enough for the current report: the faster or slower models are not simply winning because they generated much shorter or much longer answers.

## Final Recommendation

Use `gemma4-e2b-toolcall-r16:q5_k_m` as the primary deployment model.

Keep `gemma4-e2b-toolcall-r16:f16` as the quality reference model.

Keep `gemma4-e2b-toolcall-r16:q4_k_m` only as a backup option if runtime size or latency pressure becomes stricter.

Do not include Q4_0, Q3_K_M, Q3_K_S, or Q2_K in the formal deployment recommendation.


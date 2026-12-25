# Local run record

Use one new `results/<UTC>-<stage>-<seed>/` directory per run. Save the resolved
configuration, inputs manifest, raw output, measurements and error log locally.
Copy a concise summary and the manifest digest to `LOG.md`. Use `unavailable` with
a reason for missing values. Record aborted runs too.

| Record | Required fields |
| --- | --- |
| Identity | UTC start and end, objective, stage, operator, command, Git commit, dirty diff digest or clean state, parent run |
| Environment | `uv.lock` SHA-256, Python and package versions, OS build, chip, CPU and GPU cores, memory, disk, power state, background load |
| Inputs | Source IDs, immutable revisions, file SHA-256 values, license records, preprocessing version, split seed, manifest digest, group and exclusion counts |
| Model | Weights, tokenizer and template hashes, conversion command and output hashes, quantization, dtype, adapter hash or absence |
| Conditions | Arm, prompt ID and digest or absence, input visibility, thinking flag, sampler, stop policy, context and output limits |
| Run | All random seeds, realized data order, trainable parameter count, optimizer, schedule, microsteps, updates, effective batch, tokens, mask audit |
| Selection | Validation subset and rule, checkpoint candidates, scores, tie-break, chosen file and digest, freeze identifier, test access history |
| Outputs | Group IDs, arm-blinded response IDs, labels and adjudication, failures, truncations, metric definitions, estimates, intervals, per-seed variation |
| Resources | Time to first token, full latency, prompt and generated token counts, tokens/s, MLX peak bytes, process RSS, pressure, swap delta |
| Interpretation | Deviations, retry reasons, limitations, conclusion and next decision |

Use SHA-256 on the exact bytes, for example `shasum -a 256 uv.lock configs/study.toml`.
Record the actual state used for each run. A seed alone does not guarantee
bit-identical GPU outputs. Redact secrets and machine identifiers. Keep raw
dialogues, answers and identifiable details out of the journal.

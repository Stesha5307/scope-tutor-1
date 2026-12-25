# Inputs and attribution

Checked on 2026-12-25 against publisher metadata, licenses and the paper.
Both source revisions and the downloaded files have been verified.
Source data and model weights are excluded from Git.

| Input | Source commit | License evidence and handling |
| --- | --- | --- |
| Qwen team, Qwen3-4B | [1cfa9a7](https://huggingface.co/Qwen/Qwen3-4B/commit/1cfa9a7208912126459214e8b04321603b3df60c) | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE). Retain the license, applicable notices and attribution. Mark modifications for any distribution. |
| Macina et al., MathDial | [acc3878](https://huggingface.co/datasets/eth-nlped/mathdial/commit/acc3878459e0bd8c04ab840056572f0b8b1abe1f) | The [dataset card](https://huggingface.co/datasets/eth-nlped/mathdial) and [maintainers](https://github.com/eth-nlped/mathdial#license) specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the authors, link the source and license, cite the paper and indicate changes. |
| Underlying GSM8K problems | Distributed within MathDial | [MIT, OpenAI 2021](https://github.com/openai/grade-school-math/blob/master/LICENSE). Preserve copyright and permission notices with copies or substantial portions. |

For the [pinned dataset card](https://huggingface.co/datasets/eth-nlped/mathdial/blob/acc3878459e0bd8c04ab840056572f0b8b1abe1f/README.md),
the license and revision agree with the Hub metadata captured at download.
The training file contained 7,181,555 bytes and matched Git blob
`eb08d357cd1ee1cd60d6787356122ff9dced3ff4`. Its SHA-256 is recorded in
[the split receipt](../configs/mathdial.lock.json). See [data preparation](DATA.md)
for modifications, exclusions and verification.

The MathDial maintainers note that older README text listed CC BY-SA and was
corrected in November 2026. Retain the evidence associated with the exact
snapshot. Resolve any discrepancies before use. Review rights and privacy again
before any future release of examples, generated outputs or adapters. No external
release is part of this work.

The [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B) identifies a
post-trained 4B model with a switch for thinking mode. Here “base” means this
unmodified chat-capable checkpoint. The distinct raw `Qwen3-4B-Base` checkpoint
would change the baseline. The [architecture](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
has 36 layers. Pin the tokenizer and template to the same revision as the model.
The [model receipt](../configs/qwen.lock.json) pins the original 11 files
and identifies the local 4-bit conversion made in Phase 3. All conditions
share this conversion. Original and working copies retain the license.

## Study citation

Jakub Macina, Nico Daheim, Sankalan Chowdhury, Tanmay Sinha, Manu Kapur,
Iryna Gurevych and Mrinmaya Sachan (2023).
[MathDial: A Dialogue Tutoring Dataset with Rich Pedagogical Properties Grounded in Math Reasoning Problems](https://aclanthology.org/2023.findings-emnlp.372/).
Findings of EMNLP, pp. 5602–5621. DOI 10.18653/v1/2023.findings-emnlp.372.

The [data split description on PDF page 7](https://aclanthology.org/2023.findings-emnlp.372.pdf#page=7)
reports that roughly 60% of upstream test problems occur in training. Human
teachers interacted with simulated students. Both facts constrain interpretation.
Report filtering, grouping, role conversion, masking and exclusions as changes
to the source dataset.

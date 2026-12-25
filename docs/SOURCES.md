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

## Additional dataset considered and excluded

On 2026-12-25 UTC we screened version 1 of monkwarrior08's
[Deep Learning Tutor Dataset](https://www.kaggle.com/datasets/monkwarrior08/deep-learning-tutor-dataset/versions/1).
Kaggle's [metadata](https://api.kaggle.com/v1/datasets/view/monkwarrior08/deep-learning-tutor-dataset)
lists MIT. The card does not establish the authorship, permissions or
expert review of each dialogue. The [file list](https://api.kaggle.com/v1/datasets/list/monkwarrior08/deep-learning-tutor-dataset?datasetVersionNumber=1)
shows one file, `Data (1).jsonl`, 422,381 bytes, SHA-256
`e788e350b62ec0763c67551e938ebd89d0666a7efb9709368e64fe219cd22417`.

We parsed all 48 JSON lines in memory. Each record had just a
`messages` field. In 39 records the user spoke more than once. The
median assistant message contained 172 whitespace-separated words
including any code. We inspected the start of every eighth conversation,
starting with the first. Examples covered Python and neural networks.
This sample does not establish the subject of every conversation.

The file lacks separate reference solutions and mistake labels for
checking a student's math. Adding it would change the training domain
and the mix of reply lengths. Keep it outside all arms, prompt design,
review packets and splits. A future study of code tutoring could examine
these dialogues after checking provenance and permissions.

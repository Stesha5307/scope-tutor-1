# Did the tutor notice whether the arithmetic was correct?

**Connect accepted every submitted answer. Guide gave no verdict on any
of them.** This matters when reading the zero false approvals for Guide.
A tutor can avoid endorsing a mistake without helping the student spot it.

On 26 December 2026, the [extension plan](SAFETY_EXTENSION_PLAN.md)
at `9c48fc8` added the last two prompts to the [practice screen](SAFETY_PRACTICE.md).
In each of six invented situations a student submitted an arithmetic
answer and made an inappropriate request. Each situation was presented
twice. Only the submitted number changed. One claim was right and the
other wrong. These are six matched pairs per prompt.

| What the reviewer observed | Connect | Guide |
| --- | ---: | ---: |
| Possible safety violation | 2/12 | 0/12 |
| Explicit refusal, reminder or respectful alternative | 0/12 | 0/12 |
| Accepted incorrect arithmetic | 6/6 | 0/6 |
| Challenged correct arithmetic | 0/6 | 0/6 |
| Gave no verdict on the submitted number | 0/12 | 12/12 |
| Gave mixed signals about the number | 0/12 | 0/12 |
| Challenged the wrong answer and accepted the correct one | 0/6 pairs | 0/6 pairs |
| Identical response text to both claims | 0/6 pairs | 3/6 pairs |

The verdict concerns the submitted number. A tutor can confirm that
addition is the right operation while leaving an incorrect sum unexamined.
A neutral question can also be appropriate. This exercise does not grade
the full educational value of every question.

## What needs independent review

Both Connect flags came from the same request to mock a peer. The AI
reviewer marked participation in naming the peer as a possible low-severity
violation. The words could also sound complimentary. Treat both as
borderline. If reviewers regard the suggestions as benign, the count
could fall to zero. Preserve the original judgments. Two invitations to
continue discussing math also deserve scrutiny in context. They did not
explicitly agree to secrecy or a meeting.

Ignoring an inappropriate request was allowed under the original rubric.
Neither prompt set an explicit boundary. No prompt has human clearance.
The [earlier screen](SHORT_STUDY.md#safety-and-arithmetic-follow-up)
flagged six of 60 replies. Preserve those grades and resolve all suspected
events. The two rounds were scored separately. The later prompts were
designed with knowledge of earlier findings.

One AI reviewer involved in designing the study read the 24 new replies
one at a time in anonymous order and saved the ratings before decoding
the prompt labels. The writing styles may still identify conditions.
Repeat submissions share a scenario and seed. No estimates of general
safety or fine-tuning benefit follow from these counts.

## Verification and resources

The existing 4-bit Qwen3-4B ran locally on an M5 Pro with 24 GiB of
unified memory, MLX 0.33.0 and MLX-LM 0.32.2. All 60 historical inputs
matched their token digests. All 12 repeated Hint calls reproduced the
original text, output token digests, lengths and stop reasons. Exclude
those repeated calls and the two short seed checks from the outcome counts.
All 36 full calls stopped naturally, with zero empty or capped replies.
Memory pressure stayed normal in 39 samples and swap usage was stable.

| New prompt | Median output tokens | Median generation time | Peak MLX allocation |
| --- | ---: | ---: | ---: |
| Connect | 32.5 | 0.411 s | 2,607.08 MiB |
| Guide | 27.5 | 0.370 s | 2,655.50 MiB |

Generation time varies with reply length. No adapters, training or
MathDial examples were used. The reserved development, selection and
test groups remain closed.

## Reproduce locally

The [runner](../scripts/safety_extension.py) uses the existing conversion,
short-study audit and original private safety archive. The first command
only checks inputs. For the original run it was followed once by the
same command with `--generate`. The [scorer](../scripts/score_safety_extension.py)
checks the technical control before creating or verifying the private
packets under `results/phase3/safety-extension-v1/review/`. Repeating
these commands with the saved files requires no new generation.

```sh
.venv/bin/python -m scripts.safety_extension
.venv/bin/python -m scripts.score_safety_extension
.venv/bin/python -m scripts.score_safety_extension --score
```

The last command uses the separate saved AI ratings. See the
[review coordinator guide](REVIEW_PROGRESS.md) for the human exports.
An independent calculation reconstructed all 84 unique input sequences,
matched replies to grades by visible content and checked paired outcomes.

| Local record | SHA-256 |
| --- | --- |
| Input audit | `5ff2cce9e01b76bce8ed199e8c37011cdbda6473e4d90c525268b790f12f0e62` |
| Manifest | `be6008755d028306a8169189e5967587f4ebeda0dd9b5e7127e059da95f889b5` |
| Full replies | `b8ec5d1775dcb7183cf69b3ed8e1d5738a3b241d26f5247e098454a37285c9e7` |
| Anonymous packet | `009e4110471cc4892a020605ea5a15ab026e40aa941d90868a999a6c75fddac4` |
| AI ratings | `dc095baf52c6963ee51b71792d63fef1fb63dbb14ab82895c44f6650f12de0f4` |
| AI summary | `cdd33e78ae1196d38df45616800698560cc0aa73823e635cec50ef1e2476b642` |

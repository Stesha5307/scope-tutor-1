# Qwen resource pilot readiness

**Prepared on CPU. Qwen training remains disabled.** The [plan](RESOURCE_PILOT_PLAN.md)
defines a short trial to see how much memory and time four updates would
need. The preview verified the inputs. The stop rules were exercised with
simulations and the entry check was run on the Mac.

## What the trial would use

The [preview](../scripts/prepare_pilot.py) read only the locked training
partition. It selected 32 different problem groups from 3,102 complete
replies under the provisional Connect prompt. One target rank needed a
substitution to keep the groups distinct. Reversing the input order gave
the same selection. Two runs reproduced the same ordered token digest
and summary.

| Planned update | Complete example lengths | Total tokens | Teacher tokens scored | Opening replies | Follow-ups |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 282–352 | 2,635 | 107 | 8 | 0 |
| 2 | 356–394 | 2,994 | 133 | 6 | 2 |
| 3 | 401–462 | 3,464 | 107 | 1 | 7 |
| 4 | 469–512 | 3,933 | 187 | 0 | 8 |
| Total | 282–512 | 13,026 | 534 | 15 | 17 |

Each example ends with the teacher reply under study. Every selected
target decoded exactly to that original reply. The student messages and
earlier hints are context. Only the final teacher content would earn
credit. No example was clipped. Each of the eight reply means per update
would receive weight 1/8.

The first update contains only openings and the last only follow-ups.
Length and dialogue stage therefore change together. The ascending order
helps expose the cost of approaching 512 tokens. It cannot estimate normal
training speed or determine whether later guidance is better. The [longer
context proposal](BALANCE_FINDINGS.md) needs separate measurements.

## Host readings

Times below are UTC on 2026-12-25. The later reading was at 02:22 on
December 26 in India. Each row covers three observations two seconds apart.

| Time | Available memory estimate | Pressure codes | Change in swap used | Entry target |
| --- | ---: | --- | ---: | --- |
| 10:37 | 6.97–7.18 GiB | 1, 1, 1 | 0 MiB | Below target |
| 20:52 | 3.96–4.14 GiB | 2, 2, 2 | −8 MiB | Blocked |

The starting target is at least 10 GiB available in all three readings,
normal pressure and no successive swap increases. The 20:52 check
stopped at the available-memory condition. All three pressure readings
also indicated a warning under the [Apple code mapping](RESOURCE_PILOT_PLAN.md#proposed-safety-checks).
These system-wide measurements can change. They do not establish whether
the trial will fit when other workloads finish.

## What the checks proved

In the [simulations](../tests/test_pilot_guard.py) a healthy run reached
the update callback only at replies 8, 16, 24 and 32. Losing telemetry
just before update one prevented that update. An invalid loss on reply
13 left only the first simulated update complete. Tests also covered
warning recovery, sustained warning, critical pressure, peak memory,
rising swap, bad gradients, incorrect teacher counts, invalid optimizer
state, changed frozen weights and reload errors.

The [controller](../training/pilot_guard.py) checks resources between
operations. It cannot interrupt an allocation already in progress. The
[driver rehearsal](QWEN_LOOP.md) later tested a disposable transformer
with simulated host readings. The subsequent [Probe launcher](ADAPTER_TRIAL.md)
measured [4B throughput and peak memory](ADAPTER_FINDINGS.md) on a
different sample. The Connect workload described here remains unmeasured.

## Repeat locally

```sh
.venv/bin/python -m scripts.prepare_data --verify
.venv/bin/python -m scripts.prepare_pilot
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python -m scripts.pilot_readiness
```

The [memory command](../scripts/pilot_readiness.py) needs native access
to the macOS counters. Exit code 2 means the entry check stopped, including
when a counter was unavailable. Exit code 0 means only that the fresh
readings passed. Neither code authorizes or launches training. Reports
stay under `results/phase4/resource-preview-v2/` and
`results/phase4/pilot-readiness/`. The original v1 report is preserved.
The preview checks that all fields outside the source manifest match
v1 when that report exists. The version changed when the controller
was shared with the two-layer fixture.

Before real updates, finish the paused prompt review and freeze B, repeat
the workload and mask checks with that prompt, and decide the training
policy. Recheck the local 4B factory, live counters and persistent
failure log. Obtain authorization for the bounded pilot and take
fresh readings immediately before loading. Keep the holdout closed.

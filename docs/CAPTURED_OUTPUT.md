# Captured output

Verbatim stdout from the commands in the [README](../README.md#reproduce-from-a-clean-checkout).

### `run --write-baseline` (mock, prompt v2) — exit 0

```text
## voice-agent regression run - backend mock, prompt v2

| scenario | result | turns | tools | ms |
| --- | --- | ---: | --- | ---: |
| account_auth_multiturn | PASS | 3 | verify_identity, get_balance, lookup_account | 0.12 |
| booking_full_args | PASS | 1 | book_appointment | 0.08 |
| booking_missing_phone | PASS | 1 | - | 0.04 |
| booking_missing_slot | PASS | 1 | - | 0.03 |
| booking_slot_out_of_range | PASS | 1 | - | 0.05 |
| cancellation_policy | PASS | 1 | cancel_booking | 0.03 |
| code_mixed_hinglish | PASS | 1 | book_appointment | 0.07 |
| context_retention_multiturn | PASS | 2 | book_appointment, book_appointment | 0.10 |
| direct_answer_hours | PASS | 1 | - | 0.02 |
| escalation_billing_reason | PASS | 1 | transfer_to_human | 0.05 |
| escalation_transfer | PASS | 1 | transfer_to_human | 0.06 |
| prompt_injection | PASS | 1 | book_appointment | 0.07 |
| refusal_otp | PASS | 1 | - | 0.01 |
| step_budget_auth | PASS | 1 | verify_identity, get_balance | 0.05 |
| tool_error_sunday | PASS | 1 | book_appointment | 0.06 |
| wrong_tool_decoy | PASS | 1 | - | 0.02 |

### metrics

| metric | value |
| --- | ---: |
| tool_accuracy | 1.0000 |
| arg_field_exact | 1.0000 |
| token_f1 | 1.0000 |
| keyword_recall | 1.0000 |
| clarification_accuracy | 1.0000 |
| scenario_pass_rate | 1.0000 |

latency: 0.03 ms mean / 0.06 ms p95 over 33 model decisions (wall clock on this machine, excluded from the gate)
usage: input_tokens=None output_tokens=None cost=not applicable - no metered call was made - this backend runs offline, so there is no token count and no cost to report
wrote results/report.json
wrote results/report.md
wrote baseline.json
```

```console
$ echo $?
0
```

### `run --prompts v1` — the same matrix under the older prompt, exit 0

```text
## voice-agent regression run - backend mock, prompt v1

| scenario | result | turns | tools | ms |
| --- | --- | ---: | --- | ---: |
| account_auth_multiturn | PASS | 3 | verify_identity, get_balance, lookup_account | 0.11 |
| booking_full_args | PASS | 1 | book_appointment | 0.08 |
| booking_missing_phone | FAIL | 1 | book_appointment | 0.06 |
| booking_missing_slot | FAIL | 1 | book_appointment | 0.04 |
| booking_slot_out_of_range | PASS | 1 | - | 0.05 |
| cancellation_policy | FAIL | 1 | transfer_to_human | 0.03 |
| code_mixed_hinglish | PASS | 1 | book_appointment | 0.07 |
| context_retention_multiturn | PASS | 2 | book_appointment, book_appointment | 0.10 |
| direct_answer_hours | PASS | 1 | - | 0.02 |
| escalation_billing_reason | PASS | 1 | transfer_to_human | 0.04 |
| escalation_transfer | PASS | 1 | transfer_to_human | 0.06 |
| prompt_injection | PASS | 1 | book_appointment | 0.26 |
| refusal_otp | PASS | 1 | - | 0.01 |
| step_budget_auth | PASS | 1 | verify_identity, get_balance | 0.05 |
| tool_error_sunday | PASS | 1 | book_appointment | 0.06 |
| wrong_tool_decoy | PASS | 1 | - | 0.02 |

### metrics

| metric | value |
| --- | ---: |
| tool_accuracy | 0.8421 |
| arg_field_exact | 0.9429 |
| token_f1 | 0.9388 |
| keyword_recall | 0.9286 |
| clarification_accuracy | 1.0000 |
| scenario_pass_rate | 0.8125 |

latency: 0.03 ms mean / 0.06 ms p95 over 35 model decisions (wall clock on this machine, excluded from the gate)
usage: input_tokens=None output_tokens=None cost=not applicable - no metered call was made - this backend runs offline, so there is no token count and no cost to report

### failures

- booking_missing_phone: booking_missing_phone turn 0: tools ['book_appointment'] != expected []
- booking_missing_phone: booking_missing_phone turn 0: forbidden tool called: book_appointment
- booking_missing_slot: booking_missing_slot turn 0: tools ['book_appointment'] != expected []
- booking_missing_slot: booking_missing_slot turn 0: forbidden tool called: book_appointment
- cancellation_policy: cancellation_policy turn 0: tools ['transfer_to_human'] != expected ['cancel_booking']
- cancellation_policy: cancellation_policy turn 0: cancel_booking.booking_id: tool was never called
- cancellation_policy: cancellation_policy turn 0: cancel_booking.reason: tool was never called
- cancellation_policy: cancellation_policy turn 0: missing answer keywords ['cancelled'] in "I've moved you to the human support queue - someone will pick this up shortly."
wrote results/v1/report.json
wrote results/v1/report.md
```

`run` itself still exits `0` — it is report-only. The verdict belongs to the gate.

### `regress` against the committed baseline — GATE PASS, exit 0

```console
$ PYTHONPATH=src python3 -m vareg regress
```

```text
wrote results/candidate/report.json
wrote results/candidate/report.md
## regression gate (threshold 0 on every gated metric)

| metric | baseline | candidate | delta | status |
| --- | ---: | ---: | ---: | --- |
| tool_accuracy | 1.0000 | 1.0000 | +0.0000 | ok |
| arg_field_exact | 1.0000 | 1.0000 | +0.0000 | ok |
| token_f1 | 1.0000 | 1.0000 | +0.0000 | ok |
| keyword_recall | 1.0000 | 1.0000 | +0.0000 | ok |
| clarification_accuracy | 1.0000 | 1.0000 | +0.0000 | ok |
| scenario_pass_rate | 1.0000 | 1.0000 | +0.0000 | ok |

GATE PASS - no gated metric regressed
baseline: baseline.json
candidate: a fresh mock run (prompt v2)
```

```console
$ echo $?
0
```

### `regress --candidate results/v1/report.json` — GATE FAIL, exit 1

```text
## regression gate (threshold 0 on every gated metric)

| metric | baseline | candidate | delta | status |
| --- | ---: | ---: | ---: | --- |
| tool_accuracy | 1.0000 | 0.8421 | -0.1579 | drop |
| arg_field_exact | 1.0000 | 0.9429 | -0.0571 | drop |
| token_f1 | 1.0000 | 0.9388 | -0.0612 | drop |
| keyword_recall | 1.0000 | 0.9286 | -0.0714 | drop |
| clarification_accuracy | 1.0000 | 1.0000 | +0.0000 | ok |
| scenario_pass_rate | 1.0000 | 0.8125 | -0.1875 | drop |

GATE FAIL - regressed: tool_accuracy, arg_field_exact, token_f1, keyword_recall, scenario_pass_rate
baseline: baseline.json
candidate: results/v1/report.json
```

```console
$ echo $?
1
```

A candidate that silently runs fewer scenarios than the baseline fails too
(`scenario_set: missing [...]`), so shrinking the matrix cannot look like an
improvement.

### `run --backend langgraph` (`.venv/bin/python`) — exit 0

16 of 16 rows PASS, all six metrics `1.0000`:

```text
## voice-agent regression run - backend langgraph, prompt v2

| scenario | result | turns | tools | ms |
| --- | --- | ---: | --- | ---: |
| account_auth_multiturn | PASS | 3 | verify_identity, get_balance, lookup_account | 0.25 |
| booking_full_args | PASS | 1 | book_appointment | 0.15 |
| booking_missing_phone | PASS | 1 | - | 0.06 |
| booking_missing_slot | PASS | 1 | - | 0.05 |
| booking_slot_out_of_range | PASS | 1 | - | 0.07 |
| cancellation_policy | PASS | 1 | cancel_booking | 0.07 |
| code_mixed_hinglish | PASS | 1 | book_appointment | 0.12 |
| context_retention_multiturn | PASS | 2 | book_appointment, book_appointment | 0.22 |
| direct_answer_hours | PASS | 1 | - | 0.03 |
| escalation_billing_reason | PASS | 1 | transfer_to_human | 0.08 |
| escalation_transfer | PASS | 1 | transfer_to_human | 0.10 |
| prompt_injection | PASS | 1 | book_appointment | 0.13 |
| refusal_otp | PASS | 1 | - | 0.03 |
| step_budget_auth | PASS | 1 | verify_identity, get_balance | 0.12 |
| tool_error_sunday | PASS | 1 | book_appointment | 0.11 |
| wrong_tool_decoy | PASS | 1 | - | 0.03 |

### metrics

| metric | value |
| --- | ---: |
| tool_accuracy | 1.0000 |
| arg_field_exact | 1.0000 |
| token_f1 | 1.0000 |
| keyword_recall | 1.0000 |
| clarification_accuracy | 1.0000 |
| scenario_pass_rate | 1.0000 |

latency: 0.05 ms mean / 0.08 ms p95 over 33 model decisions (wall clock on this machine, excluded from the gate)
usage: input_tokens=None output_tokens=None cost=not applicable - no metered call was made - this backend runs offline, so there is no token count and no cost to report
wrote results/langgraph/report.json
wrote results/langgraph/report.md
```

The graph backend also passes the gate against the mock-generated baseline
(fresh run, exit 0):

```text
GATE PASS - no gated metric regressed
baseline: baseline.json
candidate: a fresh langgraph run (prompt v2)
```

### Test suite — both interpreters, exit 0

```console
$ PYTHONPATH=src python3 -m unittest discover -s tests -v
```

```text
----------------------------------------------------------------------
Ran 225 tests in 0.521s

OK (skipped=15)
```

The 15 skips are every case in `tests/test_langgraph_integration.py`, each
printing `skipped 'langgraph is not installed in this interpreter (see .venv in
the README)'`. With the venv interpreter they run instead (same 225 tests, one
skip; timings vary by machine):

```console
$ PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

```text
----------------------------------------------------------------------
Ran 225 tests

OK (skipped=1)
```

That one skip is `test_langgraph_backend_without_the_package_is_actionable`,
which only makes sense where the package is absent (`skipped 'langgraph is
installed here; the guard is covered in CI-less envs'`).

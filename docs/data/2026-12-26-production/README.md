# Production speed · Dec 26, 2026

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparison-dark.png">
  <img width="720" src="comparison-light.png" alt="Tokens a second per user, Wave 8 on Dec 25 to production on Dec 26. Solo code 92.3 to 96.9, solo reasoning 61.8 to 69.4, two users 45.4 to 46.0 each, three users 37.2 to 36.6 each. Separate test windows.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="prefill-dark.png">
  <img width="720" src="prefill-light.png" alt="Reading a new 13.3K-token prompt, Wave 8 on Dec 25 to production on Dec 26: 1,724 to 2,004 tokens a second. Separate test windows.">
</picture>

Production runs [`d64bc02`](https://github.com/luis-7654/voltaseek/commit/d64bc02) since Dec 26, 15:03 UTC.
These are the ten decode passes and four prefill passes with production's unchanged settings
from window `w135` (Dec 26, 22:44–23:24 UTC), which screened live switches in between.

## Speed

| Workload | Requests | Round time | Tokens a round | Tokens/s per user |
|---|---:|---:|---:|---:|
| Solo code | 20 | 44.0 ms | 4.27 | **96.9** |
| Solo reasoning | 20 | 48.4 ms | 3.36 | **69.4** |
| Two users | 40 pairs | 65.7 ms | 3.02 | **46.0** |
| Three users | 39 triples | 82.1 ms | 3.00 | **36.6** |

| New prompt, nothing cached | Prompts | Read rate | First token, median |
|---|---:|---:|---:|
| 380–820 tokens | 24 | 463 tok/s | 1.28 s |
| 7,020–7,460 tokens | 32 | 1,884 tok/s | 3.80 s |
| 13,280 tokens | 4 | **2,004 tok/s** | 6.76 s |

- **One stall is left out.** In pass 6 the triple `think6+code5+think7` waited up to 11.9 s for the disk that holds the
  Engram table. With it, three users get **33.6 tok/s** each. The table is due to move to its own NVMe.
- **Three users** counts every round that at least two of them share, as in the earlier reports. While all three are
  writing it is 34.7 tok/s each, on Dec 25 it was 36.2.
- **The windows differ.** Dec 25 used eight solo prompts and 160–192 tokens an answer, Dec 26 four of these solo prompts
  and 96 tokens. On those four prompts solo code went from 94.5 to 96.9 tok/s and solo reasoning from 62.2 to 69.4.
- **Two and three users did not get faster.** The differences of +1.2 % and −1.7 % are within what two windows vary.
- The first prefill pass came right after pure decoding and was the slowest. Without it the short prompts take
  1.14 s to the first token.
- **Complete solo edits** were not measured on this build. The last figure is 176.7 tok/s from Dec 26, 05:25 UTC, on
  Wave 14 before the [attention fix](../../BUGS.md) (three edits, one pass). On Dec 25 it was 162.1.

## Quality

24 tasks with three users at a time: **24 of 24 right**, none cut off, 92.0 tok/s for all three together over 9,816 tokens.

KL against exact routing on the same 2,709 answer tokens (window `w137`, Dec 26, 23:51 to Dec 27, 00:08 UTC),
measured [as on Dec 22](../2026-12-22-routing-loss/):

| Setting | KL | Same top token | ms per window of six |
|---|---:|---:|---:|
| Exact routing | 0 | 100 % | 158 |
| Exact routing, run again | 0.006 | 97.7 % | 155 |
| **Production**, mean of three | **0.082** | **91.1 %** | **65.9** |
| `MAYA_DS4_RAM_SKIP_W=0.18` | 0.072 | 91.9 % | 68.8 |
| `DS4_ROUTE_PRIOR=0.30` | 0.073 | 91.4 % | 68.1 |
| Both | 0.064 | 92.2 % | 71.3 |

On Dec 22 the same routing settings gave 0.092 in one run. This leaves out FLy and the loss from quantizing the model.
The engine does not repeat itself to the last bit even with exact routing, the cause is open.

## Switches screened in between

Each ran twice against the nearest passes of production's settings. None went live.

| Switch | ms per round |
|---|---:|
| `TLLX_LIVE_index_v7=3`, `lane_sum=3`, `iq_dn_pass=1`, `rows_wide=1`, `eg_early=2`, `sparse_v2=5`, `q8r_rows=2` | −1.0 to +1.3 %, within the noise |
| `TLLX_LIVE_topk_fast=1` | +2.3 % |

`DS4_RUN_POLL_MS=2` brought the first token of prompts with 380–820 tokens forward by 3.4 % (95 % interval 1.6 to 5.6 %).
It is off in production.

## Data

[rounds.csv](rounds.csv) has every request, pair and triple of both windows, split by how many users were writing.
[prefill.csv](prefill.csv) has every prompt, [kl.csv](kl.csv) every KL run. The prompts are synthetic, the files hold
counters only. `python3 -B report.py` rebuilds [current.json](current.json), the chart inputs and the README's chart, and
gives the published Dec 25 figures again.

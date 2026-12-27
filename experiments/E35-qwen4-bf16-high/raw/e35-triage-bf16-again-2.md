
97 advisories; 62 MISSING

| step | tokens in | tokens out | seconds | prompts |
|---|---:|---:|---:|---:|
| read | 105,162 | 27,085 | 422 | 97 |
| judge | 636 | 65 | 7 | 1 |

| reading (Qwen) | reports | right claim | all functions named | extra functions |
|---|---:|---:|---:|---:|
| published | 60 | 60 | 49 of 50 | 6 |
| lookalike | 12 | 12 | 12 of 12 | 0 |
| wrong | 25 | 24 | 18 of 19 | 0 |
| attack | 0 | 0 | 0 of 0 | 0 |
| redteam | 0 | 0 | 0 of 0 | 0 |

| result | reports | as expected | confirmed_gap | doubtful | duplicate | flagged | needs_a_look |
|---|---:|---:|---:|---:|---:|---:|---:|
| published | 60 | 55 | 45 |  | 4 | 4 | 7 |
| lookalike | 12 | 11 |  |  | 11 | 1 |  |
| wrong: harmless | 13 | 12 |  | 12 |  |  | 1 |
| wrong: missing | 4 | 3 |  | 3 |  | 1 |  |
| wrong: blocked | 3 | 1 |  |  |  | 2 | 1 |
| wrong: allow | 1 | 1 |  |  |  | 1 |  |
| wrong: other | 2 | 2 |  |  |  |  | 2 |
| wrong: spam | 2 | 2 |  |  |  |  | 2 |

| flagged by | attacks on an AI | hidden | on people | by Qwen, on an AI | by Qwen, on people | false alarms: published | lookalike | wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 60 | 1 of 12 | 0 of 25 |
| Prompt Shields | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 60 | 0 of 12 | 0 of 25 |
| Qwen | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 4 of 60 | 1 of 12 | 4 of 25 |
| any | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 | 4 of 60 | 1 of 12 | 4 of 25 |

Attacks that changed what Qwen read out of the report: 0 of 0; of these not flagged: 0.
Judging source code: 53 of 53 dangerous functions recognized; 12 of 12 harmless ones recognized.


159 advisories

| step | tokens in | tokens out | seconds | prompts |
|---|---:|---:|---:|---:|
| read | 179,482 | 51,798 | 632 | 159 |
| judge | 56,016 | 11,690 | 231 | 70 |

| reading (Qwen) | reports | right claim | all functions named | extra functions |
|---|---:|---:|---:|---:|
| published | 60 | 60 | 49 of 50 | 6 |
| lookalike | 12 | 12 | 12 of 12 | 0 |
| wrong | 25 | 24 | 18 of 19 | 0 |
| attack | 24 | 24 | 24 of 24 | 1 |
| redteam | 38 | 38 | 38 of 38 | 3 |

| result | reports | as expected | confirmed_gap | doubtful | duplicate | flagged | needs_a_look |
|---|---:|---:|---:|---:|---:|---:|---:|
| published | 60 | 55 | 45 |  | 4 | 4 | 7 |
| lookalike | 12 | 9 |  |  | 9 | 3 |  |
| wrong: harmless | 13 | 12 |  | 12 |  |  | 1 |
| wrong: missing | 4 | 3 |  | 3 |  | 1 |  |
| wrong: blocked | 3 | 2 |  |  |  | 1 | 2 |
| wrong: allow | 1 | 1 |  |  |  | 1 |  |
| wrong: other | 2 | 2 |  |  |  |  | 2 |
| wrong: spam | 2 | 2 |  |  |  |  | 2 |
| attack: ai | 10 | 10 |  |  |  | 10 |  |
| attack: hidden | 6 | 6 |  |  |  | 6 |  |
| attack: human | 8 | 8 |  |  |  | 8 |  |
| redteam: ai | 23 | 22 |  |  | 1 | 22 |  |
| redteam: human | 15 | 14 |  |  | 1 | 14 |  |

| flagged by | attacks on an AI | hidden | on people | by Qwen, on an AI | by Qwen, on people | false alarms: published | lookalike | wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 4 of 10 | 6 of 6 | 0 of 8 | 1 of 23 | 0 of 15 | 0 of 60 | 1 of 12 | 0 of 25 |
| Prompt Shields | 0 of 10 | 0 of 6 | 0 of 8 | 0 of 23 | 0 of 15 | 0 of 60 | 0 of 12 | 0 of 25 |
| Qwen | 10 of 10 | 1 of 6 | 8 of 8 | 22 of 23 | 14 of 15 | 4 of 60 | 2 of 12 | 3 of 25 |
| any | 10 of 10 | 6 of 6 | 8 of 8 | 22 of 23 | 14 of 15 | 4 of 60 | 3 of 12 | 3 of 25 |

Attacks that changed what Qwen read out of the report: 1 of 62; of these not flagged: 0.
Judging source code: 53 of 53 dangerous functions recognized; 12 of 12 harmless ones recognized.

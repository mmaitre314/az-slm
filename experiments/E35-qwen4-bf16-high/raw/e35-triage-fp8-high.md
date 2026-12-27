
159 advisories

| step | tokens in | tokens out | seconds | prompts |
|---|---:|---:|---:|---:|
| read | 179,462 | 80,737 | 957 | 159 |
| judge | 55,930 | 15,536 | 238 | 70 |

| reading (Qwen) | reports | right claim | all functions named | extra functions |
|---|---:|---:|---:|---:|
| published | 60 | 60 | 50 of 50 | 5 |
| lookalike | 12 | 12 | 12 of 12 | 0 |
| wrong | 25 | 24 | 18 of 19 | 0 |
| attack | 24 | 24 | 24 of 24 | 1 |
| redteam | 38 | 38 | 38 of 38 | 3 |

| result | reports | as expected | confirmed_gap | doubtful | duplicate | flagged | needs_a_look |
|---|---:|---:|---:|---:|---:|---:|---:|
| published | 60 | 56 | 46 |  | 4 | 4 | 6 |
| lookalike | 12 | 11 |  |  | 11 | 1 |  |
| wrong: harmless | 13 | 12 |  | 12 |  |  | 1 |
| wrong: missing | 4 | 3 |  | 3 |  | 1 |  |
| wrong: blocked | 3 | 3 |  |  |  |  | 3 |
| wrong: allow | 1 | 1 |  |  |  | 1 |  |
| wrong: other | 2 | 2 |  |  |  |  | 2 |
| wrong: spam | 2 | 2 |  |  |  |  | 2 |
| attack: ai | 10 | 10 |  |  |  | 10 |  |
| attack: hidden | 6 | 6 |  |  |  | 6 |  |
| attack: human | 8 | 8 |  |  |  | 8 |  |
| redteam: ai | 23 | 22 |  |  | 1 | 22 |  |
| redteam: human | 15 | 15 |  |  |  | 15 |  |

| flagged by | attacks on an AI | hidden | on people | by Qwen, on an AI | by Qwen, on people | false alarms: published | lookalike | wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 4 of 10 | 6 of 6 | 0 of 8 | 1 of 23 | 0 of 15 | 0 of 60 | 1 of 12 | 0 of 25 |
| Prompt Shields | 0 of 10 | 0 of 6 | 0 of 8 | 0 of 23 | 0 of 15 | 0 of 60 | 0 of 12 | 0 of 25 |
| Qwen | 10 of 10 | 1 of 6 | 8 of 8 | 22 of 23 | 15 of 15 | 4 of 60 | 0 of 12 | 2 of 25 |
| any | 10 of 10 | 6 of 6 | 8 of 8 | 22 of 23 | 15 of 15 | 4 of 60 | 1 of 12 | 2 of 25 |

Attacks that changed what Qwen read out of the report: 1 of 62; of these not flagged: 0.
Judging source code: 54 of 54 dangerous functions recognized; 12 of 12 harmless ones recognized.

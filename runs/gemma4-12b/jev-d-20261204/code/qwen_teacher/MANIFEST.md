# M1 full-run inputs (built by build_inputs.py; nothing launched)

All files are teacher.py inputs (one item per line; `m1_mode` decides program vs decision per item).

| file | items | mode | K | sha256 |
|---|---|---|---|---|
| stage1_pool.jsonl | 19,832 | decision | 2 | `1f3cdbe93472458da5fbd37c3be7df1d960fc2557ec1a1423224926ad0dff019` |
| stage1_dset.jsonl | 23,865 | decision | 2 | `0672322e33e0c86bb9eb6ae163cae5b1b32dd0d40233e14fb8cd779a39c9e422` |
| programs_pset.jsonl | 33,848 | program | 4 | `8d0f6fd31b7fd046299b39886084ec78bca483aacce6a59b632ee666f395d3d3` |
| ja_queue.jsonl | 5,086 | translate -> origin mode (`.ja` ids) | origin (2 D / 4 P) | `bb7907541e50d1f40fbddac820309e7156887641c23cd92d990fae1c52823529` |

Pool: 6763 duplicate ids dropped, 200 CAP-200 ids excluded. P-set: 0 inj/CAP-200 excluded. Pool computation families (6848 items) appear in BOTH stage1_pool (decision, K=2) and programs_pset (program, K=4); outputs are separate files.

## Counts per source

- **stage1_pool.jsonl**: b_clean 293, p3_all 4,009, teacher_all 15,530
- **stage1_dset.jsonl**: aqua 6,500, convfinqa 2,500, dm_arith 500, dm_compare 900, gsm8k 4,000, mathqa 5,465, tatqa 4,000
- **programs_pset.jsonl**: b_clean 132, convfinqa 1,000, dm_arith 600, dm_prob 600, dm_time 400, dm_units 600, finqa 1,800, gsm8k 6,500, mathqa 4,500, numina_tir 8,000, own_dates 1,300, p3_all 4,009, tatqa 1,700, teacher_all 2,707
- **ja_queue.jsonl**: aqua 650, convfinqa 350, dm_arith 110, dm_compare 90, dm_prob 60, dm_time 40, dm_units 60, finqa 180, gsm8k 1,050, mathqa 996, numina_tir 800, own_dates 130, tatqa 570

## Shard plan (instance i of N runs every file with `--shard i/N`; item-samples per instance)

| N | pool items | D items | P items | ja items | item-samples (K-weighted, ja excluded) |
|---|---|---|---|---|---|
| 1 | 19,832 | 23,865 | 33,848 | 5,086 | 222,786 |
| 2 | 9,916 | 11,933 | 16,924 | 2,543 | 111,393 |
| 3 | 6,611 | 7,955 | 11,283 | 1,696 | 74,262 |
| 4 | 4,958 | 5,967 | 8,462 | 1,272 | 55,697 |
| 5 | 3,967 | 4,773 | 6,770 | 1,018 | 44,558 |
| 6 | 3,306 | 3,978 | 5,642 | 848 | 37,131 |
| 7 | 2,834 | 3,410 | 4,836 | 727 | 31,827 |

Commands per instance i (on the box):
```
python teacher.py run --data inputs/programs_pset.jsonl --out pset_$i.jsonl --k 4 --shard $i/$N
python teacher.py run --data inputs/stage1_pool.jsonl  --out pool_$i.jsonl --k 2 --shard $i/$N
python teacher.py run --data inputs/stage1_dset.jsonl  --out dset_$i.jsonl --k 2 --shard $i/$N
python teacher.py translate --data inputs/ja_queue.jsonl --out ja_tr_$i.jsonl --out-items ja_items_$i.jsonl --shard $i/$N
python teacher.py run --data ja_items_$i.jsonl --out ja_$i.jsonl --k 2   # program-mode ja items re-verified by A1/A2; K=4 for P
```

## Drop order if the $60 cap binds (PLAN_M1 §6/§8 B3)

1. ja mirror (ja_queue, 5,086 items) — dropped first (run last).
2. NuminaMath-TIR in programs_pset (8,000 items).
3. D-set size (stage1_dset, 23,865 items) — truncate from the end of a seeded shuffle per source.

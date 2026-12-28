# Made-up sample data

`sample_clicks.csv` is **entirely made up**. Every reader, article and click in it comes from a random number
generator. Nothing is taken from a newsroom, from EB-NeRD, or from any real reader.

It exists to show the [data format](../docs/data_format.md) and to let you check that the code runs from start
to finish. Scores on it say nothing about how well the models work on real news data.

## Contents

| | |
|---|---|
| Clicks | 5,360 |
| Readers | 150 (`sample_user_001` to `sample_user_150`) |
| Articles | 281 different articles clicked, out of 300 generated |
| Period | 13 days, 2025-01-01 to 2025-01-13 |
| Reading sessions | 1,183 reader-days with 2 to 7 clicks each, three minutes apart |
| Topics | `Community`, `Sports`, `Arts` |
| Localities | `local`, `non-local` |

| Column | Example | Meaning |
|---|---|---|
| `user_id` | `sample_user_001` | Made-up reader |
| `article_id` | `34` | Made-up article |
| `timestamp` | `2025-01-01 18:00:00` | Time of the click |
| `category` | `Arts` | Topic of the article |
| `local_global` | `non-local` | Locality of the article |

There is no `session_id` column, so one reader's clicks on one day count as a session.

## How it is generated

`scripts/make_sample_data.py` wrote this file. Each made-up reader has one favorite topic for local stories,
one for non-local stories, and a general leaning towards local or non-local news. Each made-up article has one
topic, one locality and a random popularity.

```bash
python scripts/make_sample_data.py          # rewrites sample_data/sample_clicks.csv
```

With its default options the script reproduces the contents of this file exactly. `tests/test_sample_data.py`
checks that on the oldest and the newest supported library versions, so the file cannot drift away from the
generator.

To get a different or larger sample, write it somewhere else. Git ignores every CSV file except
`sample_clicks.csv`, so it will not be committed by accident:

```bash
python scripts/make_sample_data.py --n-users 500 --n-articles 800 --n-days 20 --seed 1 --out data/my_sample.csv
```

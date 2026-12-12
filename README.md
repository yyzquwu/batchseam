# Batchseam

I built Batchseam to check a promise I make when I set `is_elementwise=True` or `streamable=True` in Polars. If I split the input into batches, process each batch and put the results back together, do I get the same answer?

Batchseam runs your expression or callback both ways, shows the first difference it finds and can save a small failing example as a pytest test.

## Two trades, one misplaced exchange rate

```sh
uvx --python 3.12 batchseam demo fx
```

The demo multiplies every amount by the **first** exchange rate in the batch. Both trades are for 10. Watch what happens to trade 2 when it starts a new batch.

| Trade | Rate | One batch | One trade per batch |
| --- | ---: | ---: | ---: |
| 1 | 1.0 | 10 | 10 |
| 2 | 2.0 | **10** | **20** |

The demo exits **1**. The result changed at the cut after the first row. The fix is to multiply each amount by its own rate.

## Add a test to your project

Install with `python -m pip install batchseam` in a Python 3.11+ environment with Polars 2.1 or later in the 2.x series. Use `python -m pip install "batchseam==1.0.0"` to pin this release.

```python
import polars as pl
from batchseam import assert_expr_elementwise

def test_trade_conversion():
    trades = pl.DataFrame({"amount": [10, 10], "rate": [1.0, 2.0]})
    usd = (pl.col("amount") * pl.col("rate")).alias("usd")
    assert_expr_elementwise(usd, trades)
```

In a project I pass the same expression the pipeline uses. That keeps the test close to the actual code, including an inline lambda, a bound method or a multi-column expression. I still check the expected dollar values separately. A consistently wrong calculation can pass every split.

| Input | Assertion for pytest | Function that returns a report | Contract |
| --- | --- | --- | --- |
| Polars expression and DataFrame | `assert_expr_elementwise` | `check_expr_elementwise` | One output column with one value per input row |
| Series callback and Series | `assert_elementwise` | `check_elementwise` | One value per input row, even when the dtype changes |
| DataFrame transform and DataFrame | `assert_batch_invariant` | `check_batches` | The full output and concatenated batch outputs agree, even if the transform changes row count |

Use deterministic, stateless code and a fixture that fits in memory. Batchseam calls your code multiple times. A pass covers only the input and splits tested. Polars chooses its own batch boundaries at runtime.

## Reproduce a failure from the checkout

Set up the project in a virtual environment and run the two expressions in [`examples/fx.py`](https://github.com/yyzquwu/batchseam/blob/v1.0.0/examples/fx.py).

```sh
python -m pip install ".[test]"
batchseam check examples/fx.py:usd examples/trades.csv --expr --save-repro fx-repro
batchseam replay fx-repro
python -m pytest -q fx-repro
```

The check, replay and pytest test should all fail on `usd`. To try the fixed expression directly, run the following command.

```sh
batchseam check examples/fx.py:usd_fixed examples/trades.csv --expr
```

For your own regression, fix the original target in place and rerun the saved test. Replay loads **the current source**. An expression target can be a module-level `pl.Expr` or a zero-argument factory. Use a trusted Python file with the project's dependencies installed. CSV and Parquet fixtures both work.

A saved directory contains `fixture.parquet`, `repro.json` with the target and cut offsets, and a pytest test. Batchseam tries up to 128 reductions, then rechecks the saved data. Choose a new directory for each run. A pass creates no bundle. Keep the source, resources and test in the same relative locations when moving them.

**Review the fixture before sharing it.** The Parquet rows retain original values. A Series check saves the selected column only. Paths across Windows drives may be absolute.

## Find candidates in existing code

```sh
batchseam scan .
batchseam scan . --json
```

The scanner reads Python syntax without importing the project. It looks for `map_batches` calls with explicit `is_elementwise=True` or `streamable=True`. A finding gives you a source location, a callback and a proposed check. You still choose representative data.

- For a named or module-qualified function, pass the same function to the assertion. [Upstream date parser](https://github.com/sportsdataverse/sportsdataverse-py/blob/2443d9ffd8f5a493d189079814fef8d33f767bf0/sportsdataverse/_temporal.py#L13-L19)
- For an inline lambda, test the enclosing expression or extract the callback. [Geometry conversion example](https://github.com/oreilles/polars-st/blob/58dca7a693b7f005fbe031ae39160cae7c85760d/polars_st/parsing.py#L375-L384)
- For a bound method, construct the instance with the project's settings. [Interpolation example](https://github.com/crdcj/PYield/blob/5572bf034227fd782f70f6b6d0ea4f389a40397f/pyield/interpolador.py#L293)

Check ambiguous receiver types manually. Dynamic flags and wrappers can hide calls. Directory scans skip nested environments, build and dependency folders, links and recognized generated files. You can also name a file or build directory directly. An incomplete scan exits `2` and can still include findings.

## Choose a check

### Series callbacks

```python
import polars as pl
from batchseam import assert_elementwise

def parse_date(values):
    return values.str.to_date("%Y-%m-%d")

def test_parse_date():
    dates = pl.Series("day", ["2026-01-01", None, "2026-01-03"])
    assert_elementwise(parse_date, dates)
```

Try `batchseam demo dates` to see a passing conversion. With `batchseam demo center`, subtracting the batch mean changes the first result from −10 to 0. With `batchseam demo positive`, filtering three inputs down to two values fails before any split.

```sh
batchseam check examples/expressions.py:keep_positive examples/amounts.csv --series amount --save-repro positive-repro
python examples/expressions.py
```

A filter can give the same result on every split while still violating the [one-value-per-row requirement](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.map_batches.html). Use at least two rows to test a boundary. With fewer rows, a generated test can guard a length violation. After that fix, replay can still return `2` for insufficient input.

### DataFrame transforms

```sh
batchseam demo sensor --save-repro sensor-repro
batchseam check examples/transforms.py:running_total examples/amounts.csv --cuts 2
batchseam check examples/transforms.py:cents examples/amounts.csv --json
```

The sensor demo forward-fills 100 readings. Starting a batch at the only null, offset 41, loses the preceding value. Batchseam can reduce the failure to `[40, null]`. The full transform returns `[40, 40]`. Splitting the pair leaves `[40, null]`.

A running total has the same need for state across batches. A conversion to cents works row by row. For a running balance, I’d use a native cumulative expression on the full lazy frame or call the transform once on all rows.

### Control the split

The default tries up to 16 plans, including cuts near null runs. Choose one option to override it.

| CLI | Python keyword | Behavior |
| --- | --- | --- |
| `--cuts 2,5` | `cuts=[2, 5]` | Compare `[:2]`, `[2:5]` and `[5:]` as a single plan. |
| `--max-plans 32` | `max_plans=32` | Increase the search budget. |
| `--exhaustive` | `exhaustive=True` | Try each single interior cut in order until a failure. Multiple simultaneous cuts can still reveal more cases. |

Comparisons use ordered values, native Polars dtypes and exact floating-point equality. DataFrame checks include column names and order. Output offsets refer to the transformed frame. If a value comparison requires Python `Object` equality the check is inconclusive.

## Run a suite in CI

`batchseam suite examples/batchseam.toml` checks both the fixed expression and a DataFrame transform. In your own project, place `batchseam.toml` at the root and run `batchseam suite`. Fixture and source paths resolve from the manifest.

```toml
version = 1

[[checks]]
name = "trade conversion"
target = "fx.py:usd_fixed"
fixture = "trades.csv"
mode = "expr"
exhaustive = true
```

Modes are `expr`, `frame` and `series`. Series checks also need a `column`. Each check runs trusted Python in a separate process. A valid suite runs every check even after a failure.

```sh
batchseam suite batchseam.toml --save-failures batchseam-results --markdown >> "$GITHUB_STEP_SUMMARY"
```

Use a new results directory. The summary omits raw values. The JSON report at `batchseam-results/summary.json` and saved Parquet files can include project data. Restore a numbered bundle to the same relative path in a checkout and run `python -m pytest -q batchseam-results/check-0001` to reproduce it.

| Exit | Meaning for checks, demos, replay and suites |
| ---: | --- |
| 0 | All tested splits agreed. |
| 1 | A check found a mismatch, an invalid output length or an exception specific to a batch. |
| 2 | A check could not conclude, for example because of insufficient rows, invalid input or a whole-input error. This takes precedence in a suite. |

[Version 1 compatibility contract](https://github.com/yyzquwu/batchseam/blob/v1.0.0/docs/compatibility.md)

## Compare with native streaming

`python examples/streaming.py` lets Polars choose batches. In one Windows run with Polars 2.1.0, a running balance on 100,000 one-unit rows ended at 12,500 across eight batches and 100,000 on the whole input. The row-local conversion returned 100 cents both ways. The native schedule varies by environment.

[Polars documentation](https://docs.pola.rs/api/python/stable/reference/lazyframe/api/polars.LazyFrame.map_batches.html) · [Polars discussion](https://github.com/pola-rs/polars/issues/25786)

Run `python -m pytest -q` to test the checkout. To try the tagged demo directly from Git, run `uvx --python 3.12 --from git+https://github.com/yyzquwu/batchseam.git@v1.0.0 batchseam demo fx`.

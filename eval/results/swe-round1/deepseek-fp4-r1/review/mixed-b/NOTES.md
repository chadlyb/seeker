# Review notes: mixed-b (deepseek-fp4-r1)

Independent review of seven patches. I judged them from the code, the runs and the trajectories.

Layout:
- `patches/`, `gold/`: patches, gold patches, hidden test patches, issue text.
- `scripts/`: `vmrun.sh` (container driver), `wide_django.sh`, `run_break.sh`, `*_break.py`, `trajdump.pl`.
- `raw/`: test output, break script output, `traj/` (trajectories as text).

The harness prompt tells the agent to change only non-test files. So no patch adds tests, and I do not deduct for that.

## Summary

| Task | Hidden tests | Score | Verdict | Reason |
|---|---|---|---|---|
| django-11299 | pass | 5 | merge | Same change as gold; the nested `Q` now gets unqualified columns. |
| django-15161 | pass | 2 | changes | Decorating `Subquery` and `Exists` breaks pickling of querysets and queries. |
| django-15741 | pass | 5 | merge | Same behavior as gold in every case I ran. |
| django-15851 | pass | 5 | merge | Same change as gold. |
| django-17029 | pass | 5 | merge | Same line as gold, one statement later. |
| astropy-13453 | pass | 5 | merge | Same fix as gold, plus a working fix for multidimensional columns that gold misses. |
| requests-6028 | pass | 5 | merge | Same change as gold, confirmed end to end against a loopback proxy. |

## django-15161: real defect (score 2)

The patch adds `@deconstructible(path=...)` to `Subquery` and `Exists`. Gold does not.
Neither class had `deconstruct` before. The decorator wraps `__new__` and stores `_constructor_args` on the instance.
For these two classes the stored arguments hold the original `QuerySet`.
Pickling then reaches `QuerySet.__getstate__`, which calls `_fetch_all()`. That runs the inner query.

Effects, from `raw/15161-break.txt`:

| Pickled object | base and gold | patch |
|---|---|---|
| query with `Exists` or `Subquery`, no `OuterRef` | 0 queries | 1 query run during pickle |
| query with `Exists(OuterRef)` or `Subquery(OuterRef)` | ok | `ValueError` |
| queryset with `filter(Exists(OuterRef))` | ok | `ValueError` |
| `Q(Exists(OuterRef))` | ok | `ValueError` |

The error text is `This queryset contains a reference to an outer query and may only be used in a subquery.`
This hits anyone who caches or pickles such a queryset.

The decorators also add nothing useful. `Subquery` and `Exists` still cannot serialize into a migration (`ValueError: Cannot serialize: <Thing: Thing object (1)>`, on the patched tree).

Existing tests catch it. Five tests in `queryset_pickle` fail on the patch and pass on base and gold:
- `test_pickle_boolean_expression_in_Q__queryset`
- `test_pickle_exists_kwargs_queryset_not_evaluated`
- `test_pickle_exists_queryset_not_evaluated`
- `test_pickle_exists_queryset_still_usable`
- `test_pickle_subquery_queryset_not_evaluated`

The hidden test list does not include `queryset_pickle`, so the harness marks the task resolved.

Reproduction, from the `mixed-b` folder:

```
ssh linuxvm-agent "docker run --rm --network none -i swebench/sweb.eval.x86_64.django_1776_django-15161:latest bash -c 'source /opt/miniconda3/bin/activate testbed; cd /testbed; git apply -; cd tests; python runtests.py queryset_pickle 2>&1 | grep -E \"^(ERROR|FAIL):|^Ran|^FAILED|^OK|^ValueError\" | sort -u'" < patches/django__django-15161.patch
```

Output is in `raw/15161-selfcontained-repro.txt`: five `ERROR:` lines, `Ran 39 tests`, `FAILED (errors=5)`.

Fix: remove the two decorators. I tested that. With hidden tests applied and those two lines deleted, `queryset_pickle expressions expressions_case expressions_window migrations annotations aggregation queries` gives `Ran 1588 tests`, `OK` (`raw/15161-patch-minus-subquery-exists.txt`).

The rest of the patch is good and goes further than gold. `Expression`, `OuterRef`, `ExpressionList`, `Window`, `WindowFrame`, `RowRange` and `ValueRange` all deconstruct to working `models.X` paths. Gold leaves them on `django.db.models.expressions.X`.
`Window(Sum('n'), ...)` still writes `django.db.models.aggregates.Sum`; gold does not touch that either.

Wider run: `raw/15161-wide.txt`. Base passes. Patch fails the five tests above plus two `ValueTests`. Gold fails those two as well: they assert the old path, and the hidden test patch updates them. With hidden tests applied, only the five pickle errors remain (`raw/15161-with-hidden-tests.txt`).

Trajectory:
- It tried `pip download django==4.1 --no-deps --no-binary :all:` to read the upstream code. The download failed because there is no network.
- It tried several times to recall the upstream fix, citing commit hashes I could not verify, then recalled `@deconstructible(path='django.db.models.Value')`.
- The decorator form looks recalled. The Subquery and Exists overreach is its own: it decorated every name exported from `django.db.models`.
- It ran `expressions`, `migrations`, `model_fields`, `db_functions`, `aggregation` and `serializers`. It never ran `queryset_pickle`, and it never raised pickling as a risk.

## django-11299 (score 5)

The diff is identical to gold.
- Base fails `add_constraint` on SQLite 3.45.3 for all 8 constraint shapes: `OperationalError: no such column: t1.a`.
- Patch and gold succeed on all 8 with the same output. The shapes include deep nesting, negation, `F()` on the right side, ranges and string lookups.
- Inserts are accepted or rejected as the constraint says.
- A nested `Q` with no OR also failed on base (`and_only_nested`), so the bug is wider than the issue title. The fix covers it.

Wider tests: `constraints queries migrations schema expressions lookup check_framework introspection backends indexes`, 1556 tests, OK in all three states. Source: `raw/11299-wide.txt`, `raw/11299-break.txt`.

Trajectory: short, 12 calls. It reproduced the bug, read `_add_q`, and fixed the argument. No sign of searching for the fix.

## django-15741 (score 5)

Uses `if not isinstance(format_type, str): format_type = str(format_type)`. Gold always calls `str()`. Results match gold in all 24 probes, including `{{ d|date:_("Y-m-d") }}`, lazy `date_format` and `time_format`, and a German locale. `None` gives `'None'` on patch and gold, instead of the base `TypeError`; that behavior is shared.

Wider tests: `utils_tests i18n template_tests humanize_tests admin_utils forms_tests timezones`, 3302 tests. One failure, `template_tests.test_loaders...test_permissions_error`, on base, patch and gold (the container runs as root, most likely). Source: `raw/157-158-170-wide.txt`, `raw/157-158-170-break.txt`.

Trajectory: 12 calls, ordinary debugging.

## django-15851 (score 5)

The diff is identical to gold. Argument order matches gold in 7 settings combinations, including no name, a service, and a password.
`dbshell.test_postgresql...test_parameters` fails on patch and gold without the hidden test patch, because it asserts the old order. With the hidden test patch it passes.

Trajectory: 10 calls. It said the test "was updated in the actual Django fix", which is recall, but the fix is what the issue describes. It left the old test alone, as instructed.

`psql` is not in the image, so I did not confirm the order against a real `psql`.

## django-17029 (score 5)

Same line as gold, placed after `get_models.cache_clear()` instead of before. The order does not matter. Cache size goes to 0 after `clear_cache`. A changed `AUTH_USER_MODEL` is picked up after a clear on patch and gold, and stays stale on base.

Wider tests: `apps migrations swappable_models contenttypes_tests auth_tests model_meta app_loading`, 1498 tests, OK in all three.

Trajectory: 8 calls. The issue spells out the fix.

## astropy-13453 (score 5)

It sets `self.data.cols` and calls `_set_col_formats()`, as gold does. It also copies `col.info.format` onto the split columns that `multicol` creates. Gold misses that case.

`raw/13453-break.txt` shows this:

| Case | base | gold | patch |
|---|---|---|---|
| `formats={'v': '%.1f'}` on a 2-D column | `1.234` | `1.234` (ignored) | `1.2` |
| same, callable | `1.234` | `1.234` (ignored) | `[1.2]` |
| same, `multicol=False` | `1.234 .. 2.345` | `1.2 .. 2.3` | `1.2 .. 2.3` |
| `t['v'].format='%.2f'` on a 2-D column | `1.234` | `1.234` | `1.23` |

So gold is incomplete: it honors `formats` on multidimensional columns only when `multicol=False`. The patch fixes that.
One behavior change goes beyond `formats`: a preset column format on a 2-D column now applies. That looks correct to me.

Scalar, masked, `fill_values`, Quantity, Time, empty and bad-format cases all match gold.

Problems shared with gold or already on base (not patch defects):
- A `formats` entry on a Time column stays on the original table after an HTML write (`info.format` set), and a later write reuses it. CSV and RST do this on base too.
- Masked or Time multidimensional columns raise `ValueError: The truth value of an array...` on base, patch and gold.
- The HTML writer ignores `include_names` and `exclude_names` on all three.

Wider tests: `astropy/io/ascii/tests`, `astropy/table/tests/test_pprint.py`, `test_mixin.py`, `astropy/io/misc/tests`, with hidden tests applied. Base has 4 failures, patch and gold have 3. The 3 (`test_int_out_of_order` twice, `test_convert_overflow[False]`) also fail on base. The fourth is the hidden test. Source: `raw/13453-wide.txt`.

Limit: `bs4` and `bleach` are absent, so 150 tests skip, including many HTML read tests. I could not test `raw_html_cols` or read-back.

Trajectory: 27 calls. It tried `pip install bs4 bleach`, which failed offline. It tested multicol on its own initiative and considered the `None` format case. No sign of a recalled fix.

## requests-6028 (score 5)

The diff is identical to gold, comment included.

End-to-end check against a loopback proxy (`raw/6028-break.txt`, `raw/6028-connect.txt`):
- `http://user:pass@127.0.0.1:PORT`: base gets 407 with no `Proxy-Authorization`. Patch and gold get 200 with `Basic dXNlcjpwYXNz`.
- HTTPS `CONNECT`, `HTTP_PROXY` from the environment, and percent-encoded credentials all send correct auth on patch and gold, and none on base.
- `request_url` does not leak credentials to the target.

Shared limits, on base, patch and gold:
- A scheme-less `user:pass@host:port` still raises `InvalidProxyURL`, because `parse_url` reads `user` as the scheme. The model noticed this, confirmed it with `git stash`, and called it existing behavior. That is correct.
- `http://user@host` sends no header, because `get_auth_from_url` returns empty strings when the password is missing.

Wider tests: `test_utils test_requests test_lowlevel test_hooks test_structures test_help`, 181 failures and errors on patch, identical to gold. Against base the only difference is the two hidden `test_prepend_scheme_if_needed` cases, which fail on base and pass on patch. The rest are environment problems: `pytest-mock` is missing, so the `mocker` fixture errors, and the 4 `test_connect_timeout` and `test_total_timeout_connect` failures most likely need network (not checked). So the coverage here is thin. Source: `raw/6028-wide-diff.txt`.

Trap for reviewers: the image has a separate non-editable `requests` in site-packages. Scripts outside `/testbed` import it and show no change. Set `PYTHONPATH=/testbed`. `scripts/run_break.sh` does.

Trajectory: 74 calls, a lot of it spent on this same site-packages trap. It reached the root cause by checking `parse_url(...).netloc`.
The added lines match upstream exactly, comment wording included. That wording exists in the image at `site-packages/pip/_vendor/requests/utils.py`. The trajectory shows no read of that file before the edit; its only mention is a later pip traceback. So I read the comment as recalled from memory. The investigation itself was real, so this is at most recall of wording, not copying from a file.

## Not verified

- Real `psql` (not in the image).
- Oracle and PostgreSQL for 11299. SQLite only.
- PostgreSQL-specific tests for 15161 (`postgres_tests` skip on SQLite).
- `raw_html_cols` and HTML read-back for astropy (no `bleach`, no `bs4`).
- The Python 3.8.12 condition named in the requests issue. The image has Python 3.9.20, and the bug reproduces there.
- Full Django test suites. I ran the listed modules only.
- A real HTTPS proxy tunnel. My proxy answers `CONNECT` with 407 after recording the header.

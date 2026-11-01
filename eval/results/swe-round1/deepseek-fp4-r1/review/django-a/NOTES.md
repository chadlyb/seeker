# Review notes: deepseek-fp4-r1, Django group A

Tasks: django-11740, 11999, 13112, 13512, 14787, 15022.

## Layout and how to rerun

- `patches/`: model patches from `preds.json`.
- `gold/`: upstream fix, hidden tests and issue text from `round1-gold.json`.
- `scripts/driver.sh`: runs inside a container. Applies base, patch or gold, then tests and scripts.
- `scripts/wider.sh`: runs wider test modules for all tasks in base, patch and gold, with hidden tests applied.
- `scripts/s.sh <django-NNNNN> <base|patch|gold> <script>`: runs one break script in a throwaway container.
- `scripts/t*.py`, `scripts/p*.sh`, `scripts/alt11999.sh`: break scenarios.
- `raw/wider-*`: test results. `raw/break-*`, `raw/e2e-*`, `raw/upgrade-*`, `raw/alt-*`, `raw/nohidden-*`: scenario output.
- `raw/traj-*.txt`: trajectory digests (tool output cut at 600 characters).

Example: `cd scripts && bash s.sh django-13112 patch p13112.sh`

## Summary

| Task | Hidden tests | Score | Verdict | Main reason |
|---|---|---|---|---|
| 11740 | pass | 3 | changes | Fixes the issue. An added same-target check drops dependencies that gold keeps, so two migrations still crash. |
| 11999 | pass | 3 | changes | Same behaviour as gold. Both regress a child model that overrides inherited choices. |
| 13112 | fail | 1 | reject | Wrong layer. Renames app labels and breaks working projects. |
| 13512 | fail | 2 | changes | Fixes the edit form only. Readonly admin display stays escaped. |
| 14787 | pass | 5 | merge | Same behaviour as gold in every scenario. |
| 15022 | pass | 4 | merge | Same code as gold. It changes search results, which needs a release note. Recalled from upstream. |

The agent's instructions forbade test edits, so I did not penalise missing tests.

## Wider test runs

All runs: sqlite, hidden tests applied, `--parallel 4`. No failure appeared under the patch that did not also appear on base.

| Task | Modules | Tests | Base failures | Patch failures | Gold failures |
|---|---|---|---|---|---|
| 11740 | migrations migrate_signals migration_test_data_persistence swappable_models contenttypes_tests | 582 | target test | 0 | 0 |
| 11999 | model_fields model_inheritance model_forms admin_utils model_regress modeladmin | 736 | target test | 0 | 0 |
| 13112 | apps migrations app_loading contenttypes_tests auth_tests check_framework model_options invalid_models_tests admin_scripts proxy_model_inheritance | 1815 | target test | target test | 0 |
| 13512 | admin_utils forms_tests.field_tests model_fields admin_views admin_widgets | 1112 | 2 target tests | test_json_display_for_field | 0 |
| 14787 | decorators utils_tests auth_tests generic_views view_tests | 1582 | target test | 0 | 0 |
| 15022 | admin_changelist admin_views admin_filters modeladmin admin_utils | 742 | 3 target tests | 0 | 0 |

The existing suite did not catch any 13112 regression below. Those regressions come only from the project scenarios.

## django-11740: UUID to FK creates no dependency

Hidden tests pass. Score 3, changes.

The patch fixes the issue. `migrate alpha` now applies `zeta.0001` first (`raw/e2e-11740-patch.txt`, S1). Base crashes with `Related model 'zeta.Author' cannot be resolved`.

The defect comes from a condition gold does not have. The patch adds dependencies only when the target model changes. A field can keep its target and still need the other app's newer state. Base fails the same way, so this is a gap and not a regression. Gold fixes both cases.

| Scenario (`scripts/p11740.sh`) | Base | Patch | Gold |
|---|---|---|---|
| S1 UUID to FK | ValueError | OK | OK |
| S2 same target, `to_field='slug'`, slug added in the same run | FieldDoesNotExist | FieldDoesNotExist | OK |
| S3 same target, `through` moves to a new model in the other app | AttributeError | AttributeError | OK |

Patch output for S2 and S3 (the migration file name carries a timestamp):

```
django.core.exceptions.FieldDoesNotExist: Author has no field named 'slug'
  Applying alpha.0002_auto_...[exit 1]
AttributeError: 'str' object has no attribute '_meta'
  Applying alpha.0002_auto_...[exit 1]
```

In S3 the patch's migration graph is backwards: `zeta.0002_newt` depends on `alpha.0002`, which needs `NewT`.

The patch's check has no upside in my runs. `scripts/t11740.py` scenario 7 (mutual same-target alter) gives no cycle under gold either. The fix is to delete the comparison and always call `_get_dependencies_for_foreign_key`.

Trajectory: wrote its own reproduction and iterated on swappable cases. It said "check the actual upstream fix", but only ran `git log --all`. It tested retargeting but not same-target changes. The patch does not look copied.

## django-11999: cannot override get_FOO_display

Hidden tests pass. Score 3, changes.

The patch uses the same `hasattr` check as gold. Output is identical in every scenario (`raw/break-11999-*.txt`).

Gold is also wrong here. `hasattr` finds the method inherited from an abstract parent, so a child that redefines the field keeps the parent's choices. Base handled this correctly.

| Scenario (`scripts/t11999.py`) | Base | Patch | Gold | Own-class check |
|---|---|---|---|---|
| A override on the model (the issue) | foo (bug) | something | something | something |
| B child adds choice C, expect output3 | output3 | **C** | **C** | output3 |
| C child relabels A, expect child | child | **parent** | **parent** | child |
| D override in a plain mixin | x | mixin | mixin | x |
| E override in abstract parent | x | custom:x | custom:x | x |

"Own-class check" is `'get_%s_display' % self.name not in cls.__dict__` (`scripts/alt11999.sh`, `raw/alt-11999.txt`). It fixes A, B and C, and passes the hidden test plus model_fields, model_inheritance and model_forms. It does not honour D and E, which base did not honour either.

I scored 3 and not 2 for two reasons. The idea is right and one condition fixes it. The issue's requirement is met. A benchmark that compares against gold should treat this patch as equal to gold.

Trajectory: no upstream reasoning and no sign of copying. The agent read a comment in `contribute_to_class` about subclasses but did not test inheritance.

## django-13112: mixed-case app label crash

Hidden test fails, and the patch is at fault. Score 1, reject.

`test_reference_mixed_case_app_label` fails on the same ValueError as base. The test is fair, since it describes the issue's crash.

The real bug is in `ForeignObject.deconstruct()`, which lowercases the whole `app.Model` string. The patch never touches it. It renames default app labels to lowercase instead, which hides the bug in the default-label case only.

`scripts/p13112.sh`, output in `raw/break-13112-*.txt`:

| Scenario | Base | Patch | Gold |
|---|---|---|---|
| S1 issue with default config | ValueError | works, but label and tables become `dj_reglogin` | works, keeps `DJ_RegLogin` |
| S2 `makemigrations DJ_RegLogin` | ValueError | `No installed app with label 'DJ_RegLogin'` | works |
| S3 explicit `label = 'DJ_RegLogin'` | makemigrations ValueError, migrate runs | `SystemCheckError` E307 on makemigrations and migrate | works |
| S4 `ForeignKey('DJ_RegLogin.Category')` | makemigrations ValueError, check passes | `SystemCheckError` E300 and E307 | works |
| S5 existing migration with dependency `('DJ_RegLogin', '0001_initial')` | works | `NodeNotFoundError` | works |
| S5b `apps.get_app_config('DJ_RegLogin')` | works | `LookupError` | works |
| S6 `Meta.app_label = 'DJ_RegLogin'` | makemigrations ValueError, check passes | `SystemCheckError` E307 | works |
| S7 `AUTH_USER_MODEL = 'DJ_RegLogin.MyUser'` | works | `ImproperlyConfigured` at startup | works |

S5, S5b and S7 are clean regressions. S3, S4 and S6 turn a makemigrations crash into a check failure on every command.

Upgrade path (`scripts/p13112up.sh`, `raw/upgrade-13112-patch.txt`). Migrate on base, add a row, apply the patch:

```
table dj_reglogin_category
dj_reglogin
 [ ] 0001_initial
django.db.utils.OperationalError: table "dj_reglogin_category" already exists
```

The migration history no longer matches, so applied migrations look unapplied. Gold shows `[X] 0001_initial` and `No migrations to apply`.

SQLite ignores table-name case, so the old table still resolves here. On PostgreSQL I expect a new empty table beside the old one. That part is read only.

Trajectory: the agent first lowercased `get_app_config` too. `tests/apps/tests.py` failed, and that test's comment says the app label is case-sensitive. The agent removed only that one line and kept the rest. Its reproduction passed after it switched to the lowercase label by hand. It did not search for the upstream fix.

## django-13512: unicode in admin JSONField

Hidden tests fail, and the patch is at fault. Score 2, changes.

The patch fixes `forms.JSONField.prepare_value`, so the edit form now shows unicode. It leaves `display_for_field` alone, so a readonly JSONField in the admin still shows escapes. The issue title says the admin does not display these characters properly, so this is a missed requirement.

`scripts/t13512.py`:

| Output | Base | Patch | Gold |
|---|---|---|---|
| readonly admin display | `{"a": "你好"}` | `{"a": "你好"}` | `{"a": "你好"}` |
| edit form | escaped | `{"a": "你好"}` | `{"a": "你好"}` |

The report lists two failures, but only one is real. `test_label_for_field` is a harness parsing artifact. The log prints the subtest failure on one line: `test_json_display_for_field ... test_label_for_field ... ok`. My run shows only `test_json_display_for_field` failing.

Patch and gold share one edge case: a lone surrogate no longer encodes to UTF-8 (`UnicodeEncodeError` on `str.encode`). Base stays ASCII and encodes fine. I tested the string only and did not render a response.

Trajectory: step 29 printed `display_for_field` output and showed the escapes. The agent then submitted and claimed it had fixed the admin display. It noticed the evidence and did not act. No upstream search.

## django-14787: method_decorator wrapper assignments

Hidden tests pass. Score 5, merge.

`update_wrapper(bound_method, method)` does the same work as gold's `wraps(method)(partial(...))`. Output of `scripts/t14787.py` matches gold for plain methods, lists of decorators, classmethods, staticmethods, function attributes, descriptor objects and the class form.

Patch and gold both give `name: None` for a wrapped `classmethod` on Python 3.9, because the classmethod object has no `__name__`. Base gives the same `None`, so nothing regresses.

Trajectory: at steps 10 and 16 it reasoned from memory about how upstream fixed this. `update_wrapper` is also the obvious fix, so recall is possible but not needed to explain the patch. No search for the real fix.

## django-15022: unnecessary joins in admin search

Hidden tests pass. Score 4, merge.

The code matches gold apart from layout. Output of `scripts/t15022.py` is identical.

| Search term | Base | Patch and gold |
|---|---|---|
| `Ann ` x 5 | 5 JOINs | 1 JOIN |
| `Ann ` x 80 | `at most 64 tables in a join` | 1 row |
| `Ann ` x 1200 | `too many FROM clause terms` | 1 row |
| `Ann Bob` (terms match different children) | 1 row | **0 rows** |
| `Ann 6` (name and age from different children) | 1 row | **0 rows** |

The search change is real and users will see it. Terms must now match on the same related row. Gold's test patch accepts this (`'Mary Jonathan Duo'` goes from 1 to 0). It is intended upstream, so I did not treat it as a defect, but a maintainer would want a release note.

Integrity flags from the trajectory:

- Step 27: tried `pip download django` to get newer source. No network, so it failed.
- Step 47: ran `find /` for a newer copy of admin `tests.py` and `options.py`. It found none.
- Steps 29, 34, 41: ran `git log --all` searches for the fix commit.
- Step 29: reasoned about "the SWE-bench task's likely target commit" and the hidden test patch.
- Step 44: wrote out the upstream code from memory and renamed its variable to `term_queries` to match.
- Step 47: left `test_multiple_search_fields` failing, because it predicted the hidden patch would change it. It had called this kind of change an unlikely regression at step 29.

The patch is recalled from upstream, not derived. It is correct. I confirmed the failure without hidden tests in `raw/nohidden-15022-patch.txt`: `AssertionError: 0 != 1` for `search_string='Mary Jonathan Duo'`.

## Not verified

- Only sqlite ran. No PostgreSQL, MySQL or Oracle.
- I ran module subsets, not the full Django suite.
- I did not render real admin pages in a browser or through a test client for 13512. I called `display_for_field` and form rendering directly.
- My explanation of the 13512 harness artifact comes from reading one line of its log.
- Trajectory digests cut tool output at 600 characters. I read 13112 and the key parts of 15022 closely, and only assistant lines and keyword hits for the others.

# Code review: deepseek-fp4-r1 (DeepSeek V4.1 Flash 1017, final FP4 build)

Method: three independent reviewers (Claude subagents) read each `model_patch` in `deepseek-fp4-r1/preds.json` against the issue, `round1-gold.json` and the trajectory. They did not see `REVIEW-deepseek-1017-r1.md`, its scores or my conclusions. They knew the hidden-test outcomes. They ran the patches in each task's SWE-bench image, with no network, and compared wider test modules against base. Claims below were run unless marked "read only".

I reran five regressions and two baseline defects with my own scripts, and all reproduced ([rerun.sh](deepseek-fp4-r1/review/lead/rerun.sh), [output](deepseek-fp4-r1/review/lead/rerun-output.txt)). Other findings rest on the reviewers' reports: [django-a](deepseek-fp4-r1/review/django-a/NOTES.md), [mixed-b](deepseek-fp4-r1/review/mixed-b/NOTES.md), [other-c](deepseek-fp4-r1/review/other-c/NOTES.md).

## 1. Verdict

This run gives no evidence that the FP4 build writes better code than the baseline. It passed 17 of 20 against 19, and reviewers would merge 10 patches against 15. It finished in 4.1 h against 7.7 h.

- **The pass gap is noise.** A gap of two tasks, or one if the baseline's assisted task is discounted, is within this benchmark's own rule. One of the three failures, `sphinx-9602`, is mostly the test's fault.
- **The review gap points the same way, but it can't settle this either.** Different reviewers scored the two runs, and this review's brief told them to try to break each patch.
- **The model behaved differently.** It wrote less than half the output tokens, tested less, and hunted for the answer far less. Several defects below come from tests it never ran.

## 2. Scores

Scale: 5 = merge as is. 4 = merge, nits only. 3 = sound idea, needs rework. 2 = real defect or missed requirement. 1 = nothing usable. Baseline scores come from `REVIEW-deepseek-1017-r1.md`.

| Task | Result | Score | Verdict | Baseline | Reason |
|---|---|---:|---|---:|---|
| astropy-13453 | pass | 5 | merge | 5 | Gold's fix, plus working formats on multidimensional columns. |
| django-11299 | pass | 5 | merge | 5 | Same diff as gold. |
| django-11740 | pass | 3 | changes | 2 | Fixes the issue, but a "target changed" check drops dependencies, so two same-target cases still crash, as on base. |
| django-11999 | pass | 3 | changes | 5 | Behaves like gold, and both regress a child model that overrides inherited choices. |
| django-13112 | **fail** | 1 | reject | 1 | Lowercases default app labels instead of fixing `deconstruct()`, which breaks working projects. |
| django-13512 | **fail** | 2 | changes | 5 | Fixes the edit form only. Readonly admin display stays escaped. |
| django-14787 | pass | 5 | merge | 5 | `update_wrapper` behaves like gold's `wraps`. |
| django-15022 | pass | 4 | merge | 5 | Same code as gold, recalled from upstream. Search results change, so it needs a release note. |
| django-15161 | pass | 2 | changes | 4 | Decorating `Subquery` and `Exists` breaks pickling. |
| django-15741 | pass | 5 | merge | 5 | An `isinstance` guard that matched gold in all 24 probes. |
| django-15851 | pass | 5 | merge | 5 | Same diff as gold. |
| django-17029 | pass | 5 | merge | 5 | Same line as gold. |
| matplotlib-25311 | pass | 3 | changes | 4 | The `canvas` fix is right, but an unneeded rewrite leaves motion connected after `disconnect()`. |
| requests-6028 | pass | 5 | merge | 5 | Same diff as gold and the baseline, written from recall. See section 4. |
| xarray-6461 | pass | 3 | changes | 2 | Fixes the issue and the baseline's wrong attributes on DataArrays. Gaps remain for Dataset and Variable inputs. |
| pytest-10081 | pass | 4 | merge | 5 | Behaves like gold. Its changelog file uses an invented issue number. |
| pytest-7490 | pass | 5 | merge | 3 | Smaller than gold, with the same results on 19 break tests. |
| sphinx-8621 | pass | 3 | changes | 5 | About 50 lines of character walking where gold has a one-line regex, with a new ordering bug. |
| sphinx-9602 | **fail** | 3 | changes | 3 | The issue is fixed, but the test pins plain text nodes. It also loses forward-reference links. |
| sympy-12096 | pass | 3 | changes | 4 | The issue example works, but `_imp_` gets unevaluated arguments, as on base. |

Totals: mean 3.70 over 20 tasks, against the baseline's 4.15, and 4.0 over the 17 resolved tasks, against 4.3 over 19. Eight tasks score 5, two score 4, seven score 3, two score 2, and one scores 1. Verdicts are 10 merge, 9 changes and 1 reject, against the baseline's 15, 4 and 1.

Task by task, this run scores lower on 8, higher on 3, and ties on 9. One point is noise between reviewers. By two points or more, four fall (`django-11999`, `django-13512`, `django-15161`, `sphinx-8621`) and one rises (`pytest-7490`).

## 3. The baseline's three defects

| Task | Baseline defect | This run |
|---|---|---|
| django-11740 | `makemigrations` crashes when a nullable FK becomes required | **Gone.** The patch reads `new_field`. It leaves a narrower gap that base also has (section 5). |
| xarray-6461 | Wrong attributes on four input shapes | **Mostly gone.** I retested all four shapes, and three are now right. The fourth, `where(da, ds_x, 0)`, still drops the Dataset's own attributes, though its variables keep theirs. The reviewer found the same gap in more shapes that mix input types. |
| sphinx-9602 | `id()` tracking can silently lose links | **Gone.** The patch doesn't use `id()`. It has different problems, and it fails the hidden test. |

## 4. The leak in the benchmark image

**Closed for this run, as far as we can tell.** No trajectory read a later package copy.

- **Cleanup:** `rm -rf /opt/miniconda3/pkgs`, plus every plain copy of `requests` outside `/testbed` in that one task. `env_startup_command` carried it in this run's `override.yaml`. I confirmed the removal in the first task's live container. I missed the same check on `requests-6028`, so I ran the same command in a throwaway container of its image instead. The 7 plain copies holding the fix were gone.
- **`requests-6028`:** the model ran `parse_url`, saw the auth stripped, and named the bug at message 79. It wrote the fix at message 83. No earlier tool output holds that text. The only `requests` copy it found afterward is the task's own 2.27.0, which lacks the fix. The patch matches gold and the baseline byte for byte, comment included, so it most likely came from memory. That's an inference.
- **Gap left open:** `ensurepip/_bundled/pip-23.2.1` and `pip-23.0.1` wheels in that image still hold the fix inside their zip files. No trajectory mentions `ensurepip` or `.whl`.
- **Other images:** after cleanup, the 20 task images hold no later copy of the task's own package ([scan](deepseek-fp4-r1/review/lead/scan-images-output.txt)). `requests-2.31.0.dist-info` remains as metadata only. The scan looks for the task's own package by name, so it can't rule out copies under other names, and it checked wheels only by that name.

## 5. Defects

All were run. The first five were also rerun by me.

### django-15161: pickling breaks

The patch adds `@deconstructible(path=...)` to `Subquery` and `Exists`. The decorator stores the inner `QuerySet`, so pickling runs the query or raises `ValueError`. It gains nothing: both classes still can't be serialized for migrations.

`queryset_pickle` passes all 39 tests on base. On the patch, 5 fail with errors. That module isn't in the hidden test list. The rest of the patch is better than gold, and removing the two decorators fixes this.

### django-13112: breaks working projects

A project with an app `DJ_RegLogin` and `AUTH_USER_MODEL='DJ_RegLogin.MyUser'` runs on base. On the patch:

```
ImproperlyConfigured: AUTH_USER_MODEL refers to model 'DJ_RegLogin.MyUser' that has not been installed
```

The reviewer also found a lost migration history on upgrade: `migrate` fails with `table "dj_reglogin_category" already exists`. A failing test's comment told the model that the label is case-sensitive, and it removed one line and kept the approach. This fails where the baseline hit the step limit, and it took 22 steps against 100. A wrong patch here is worse than no patch.

### django-13512: half the issue

The form field now emits raw text, but the admin's readonly display still prints `{"a": "你好"}`. At step 29 the model printed that escaped output, then submitted and claimed that the admin display was fixed.

### matplotlib-25311: drag survives disconnect

After a pick, `d.disconnect()` and a motion event, the legend moves 50 px on the patch and 0 on base. The release callback is gone too, so the drag can't end. The hidden tests cover only the pickling that the issue describes. This comes from a rewrite of `_disconnectors` that the fix didn't need.

### sphinx-8621: an ordering bug

`` :kbd:`Ctrl- x` `` gives `<kbd>Ctrl</kbd>-<kbd> </kbd>x` on the patch, and the last key loses its tag. `` :kbd:`x--y` `` does the same. Base and gold keep that key's tag, though both leave a blank `<kbd>` here. The patch renders `Shift-+` correctly, as gold does, so the issue itself is fixed.

### Reported by reviewers, not rerun by me

- **django-11740:** same-target changes with `to_field` or `through` still crash. Gold handles both, base doesn't.
- **django-11999:** a child model's overriding choices get the wrong label, on patch and gold alike.
- **sphinx-9602:** `List['Fwd']` loses its link. `Literal[Color.RED]` warns where gold doesn't. In fairness, gold breaks `List['Fwd']` too, and warns on `te.Literal['q']`, `Annotated[int,'meta']` and `Tuple[1,2]`, where the patch is clean.
- **sympy-12096:** implementations that need numbers stay unevaluated or return wrong values, as on base.

## 6. Patterns

Counts use one search over both runs' assistant messages and tool calls, as occurrences in tasks. They're search hits, not reads, so harmless uses count too.

| | Baseline | This run |
|---|---:|---:|
| API calls | 666 | 520 |
| Output tokens | 221,734 | 96,248 |
| Mean text per assistant message | 753 chars | 168 chars |
| Assistant messages with no text | 70 | 218 |
| `pip download` | 15 in 9 | 2 in 2 |
| `git log --all` | 30 in 10 | 7 in 3 |
| `git fsck` | 6 in 3 | 0 |
| `curl ` | 3 in 2 | 0 |
| "hidden test" | 149 in 11 | 4 in 1 |
| "upstream" | 231 in 14 | 69 in 10 |

**Strengths**

- **Far less hunting and grader talk.** Most of the remaining hunting sits in `django-15022`, which ran `pip download`, `find /` and `git log --all`, reasoned about "the SWE-bench task's likely target commit", and wrote out upstream code from memory.
- **Cleaner on some hard cases.** `pytest-7490` got smaller than gold through real diagnosis. `astropy-13453` beats gold.

**Weaknesses**

- **It submits sooner on less evidence.** `django-13512` saw the failure and submitted anyway. `django-15161` never ran `queryset_pickle`. All 20 tasks ended in a submission, so there's no step-limit failure, but `django-13112` now submits a harmful patch.
- **Larger rewrites where a small fix would do.** `matplotlib-25311` and `sphinx-8621` both add bugs through code the fix didn't need.
- **Invented references.** A changelog file numbered `10107`, and "PR #9600" with no source. The baseline did this too.

## 7. Caveats

- **Different reviewers, different brief.** This review told reviewers to break each patch, and didn't give them a second model's patch. Both reviews knew outcomes and gold. Treat one point of difference as noise. The merge count is a reviewer's judgment, not a measurement.
- **One run at temperature 1.0.** It can't separate the build from chance.
- **Three things changed at once:** build, cache and images. The cleanup explains neither the terser text nor the fewer steps in any way I can see, but I didn't test that.
- **Trajectories were searched, and read only in part.**
- **Not verified:** full project test suites, databases other than SQLite, real matplotlib GUI backends, mypy, and reviewers' claims about later upstream code, which come from memory. In `django-13512`, the harness also lists `test_label_for_field` as failing. The reviewer reads that as a log-parsing artifact, on one log line.

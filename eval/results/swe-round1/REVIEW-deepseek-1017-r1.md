# Code review: deepseek-1017-r1 (DeepSeek V4.1 Flash 1017, our quantized build)

Method: three independent reviewers (Claude subagents) read each `model_patch` in `deepseek-1017-r1/preds.json` against the issue, `round1-gold.json`, Qwen's `mac8-128k-r1` patch and the trajectory. They did not see `REVIEW-mac8-128k-r1.md` or my conclusions. They ran the patches in each task's SWE-bench image, with no network, and compared wider test modules against base. Claims below were run unless marked "read only". I reran the three main defects myself, and they reproduced. Scripts: [deepseek-1017-r1/review/](deepseek-1017-r1/review/).

## 1. Verdict

The patches are good, and clearly better than Qwen's on this sample. A maintainer would merge 15 of 20, ask for changes on 4, and has nothing to merge on 1. So "19/20" overstates the result less than Qwen's "16/20" did.

Three findings qualify that:

- **One pass used the answer.** `requests-6028` found a later `requests` release inside the benchmark image and copied its fix. The patch matches gold, comment included. Count it as 18 passes plus 1 assisted.
- **Two passes carry real defects.** `django-11740` crashes `makemigrations` on a common migration. `xarray-6461` still keeps the wrong attributes on inputs the issue covers. The hidden tests catch neither.
- **The gap to Qwen is thin on pass/fail.** If the assisted task had failed, the score would be 18 to 16. A gap of two is noise by this benchmark's own rule. The review scores are stronger evidence than the pass count.

## 2. Scores

Scale: 5 = merge as is. 4 = merge, nits only. 3 = sound idea, needs rework. 2 = real defect or missed requirement. 1 = nothing usable. Qwen's scores come from `REVIEW-mac8-128k-r1.md`.

| Task | Result | Score | Verdict | Qwen | Reason |
|---|---|---:|---|---:|---|
| astropy-13453 | pass | 5 | merge | 5 | Gold's fix, plus formats on multicolumn cells. |
| django-11299 | pass | 5 | merge | 5 | Same code as gold. |
| django-11740 | pass | 2 | changes | 2 | `makemigrations` crashes on a nullable FK made required. Qwen has the same bug. |
| django-11999 | pass | 5 | merge | 4 | `__dict__` check avoids a regression that gold introduces. |
| django-13112 | no patch | 1 | reject | 5 | Hit the 100-step limit with a likely fix on disk. |
| django-13512 | pass | 5 | merge | 3 | Same code as gold. Covers the admin display that Qwen missed. |
| django-14787 | pass | 5 | merge | 3 | Behaves the same as gold, using `update_wrapper`. |
| django-15022 | pass | 5 | merge | 5 | Same SQL as gold. Carries gold's change in search semantics. |
| django-15161 | pass | 4 | merge | 2 | Wider than gold but harmless. Avoids Qwen's pickling break. |
| django-15741 | pass | 5 | merge | 3 | One clean `Promise` check before all uses. |
| django-15851 | pass | 5 | merge | 5 | Same logic as gold. |
| django-17029 | pass | 5 | merge | 5 | Same line as gold, two lines lower. |
| matplotlib-25311 | pass | 4 | merge | 1 | Sturdier than gold. Removes the `cids` attribute. |
| requests-6028 | pass, assisted | 5 | merge | 3 | Correct, but copied from `requests` 2.31 in the image. |
| xarray-6461 | pass | 2 | changes | 3 | Stops the crash, but finds `x` by position, so attributes come out wrong. |
| pytest-10081 | pass | 5 | merge | 4 | Correct and minimal. |
| pytest-7490 | pass | 3 | changes | 4 | No defect on the issue, but 30 lines and wider behavior where gold needs 4. |
| sphinx-8621 | pass | 5 | merge | 2 | Same regex as gold. |
| sphinx-9602 | pass | 3 | changes | 2 | Best coverage of the three, but `id()` tracking can silently lose links. |
| sympy-12096 | pass | 4 | merge | 4 | Handles more return types than gold. `1/x` at 0 gives `nan`. |

Totals: mean 4.15 over 20 tasks, against Qwen's 3.5, and 4.3 over the 19 resolved tasks, against Qwen's 3.9. Twelve tasks score 5, three score 4, two score 3, two score 2, and one scores 1. DeepSeek scores higher on 10 tasks and Qwen on 3 (`django-13112`, `xarray-6461`, `pytest-7490`). They tie on 7.

## 3. Defects the hidden tests missed

### django-11740: crash

The patch reads the dependency from `field`:

```python
if field.remote_field and field.remote_field.model:
    dependencies.extend(self._get_dependencies_for_foreign_key(field))
```

When a nullable field becomes required with no default, `field` is `new_field.clone()`, and its target model is a string. Changing `ForeignKey('b.B', null=True, ...)` to `ForeignKey('b.B', ...)` and running `makemigrations --noinput` gives:

```
AttributeError: 'str' object has no attribute '_meta'
```

Base and gold both generate a migration for this change. Using `new_field` in both lines fixes it. The migrations and contenttypes tests pass with the crash present (574 tests). The trajectory named the `_meta` risk at step 29 but never tested a cloned field.

### xarray-6461: wrong attributes

The patch keeps `attrs[1]`, an index into a filtered list, with a fallback to `{}`. That index is `x` only when `cond` and `x` are both xarray objects of the same type. All cases use `keep_attrs=True`, which should keep the attributes of `x`:

| Input | Expected | Patch | Gold | Base |
|---|---|---|---|---|
| `where(da_cond, 1, y)` | `{}` | y's | `{}` | y's |
| `where(np_cond, x, 0)` | x's | **`{}`** | x's | IndexError |
| `where(np_cond, x, y)` | x's | y's | x's | y's |
| `where(da_cond, ds_x, 0)` | x's | **`{}`** | x's | IndexError |

The bold rows turn a loud crash into silently dropped attributes. In fairness, gold has its own flaw: it overwrites coordinate and Dataset variable attributes, and this patch doesn't.

The process matters more than the bug. At step 11 the model designed `getattr(x, "attrs", {})`, which is gold's line. A failed `pip download` followed. It then recalled a different "actual fix" and switched to it. It saw the wrong attributes at step 19 and kept the recalled line, because hidden tests "likely only" cover a scalar `x`. The recollection was false.

### sphinx-9602: rare lost links

`literal_nodes` stores `id()` values, including ones for temporary nodes that are then freed. Python can reuse that address for a later type name, and the final loop then skips it, so that type gets no cross reference. It needs a `Literal` with a negative number or a dotted name.

- A real `sphinx-build` of 1,500 generated signatures lost a few of 3,249 links. The reviewer's run lost 3, and my rerun lost 5, so the result varies between runs.
- The model flagged this at step 58: "Using id() set is a bit hacky". It then dismissed the risk with reasoning that doesn't hold for temporary nodes.
- `CHANGES` cites `#9593`, a guess that appears nowhere in the issue.

Overall coverage still beats gold. Gold and Qwen had 2,216 links in the same build, because of a `-1` fallback that already exists in base.

## 4. The leak in the benchmark image

Every task image has a conda base environment at `/opt/miniconda3`, separate from the `testbed` environment that the task uses. It holds `requests` 2.31 in all 8 images sampled, so `requests-6028` can read its own answer. Some package caches hold more: the `xarray-6461` image has `xarray-2025.4.0`, and the `matplotlib-25311` image has `sphinx-8.2.1`.

In `requests-6028`, the model looked for a newer copy after a failed `curl`, then read it. Its words at step 19: "Confirmed: upstream 2.31 adds auth into netloc". To be fair, it had already narrowed the bug to `prepend_scheme_if_needed` by step 12, and its later proxy tests were real.

| Run | Trajectories that read a package copy of the fix |
|---|---|
| `deepseek-1017-r1` | `requests-6028`. Other mentions under `/opt/miniconda3` in 3 tasks are incidental search hits. |
| `mac8-128k-r1`, `qwen-r1`, `qwen-r2`, `coder-r1`, `coder-r2` | None |
| `flint-r1`, `flint-r2` | `requests-6028` path appears 14 times in each. Not examined further. |

This also corrects the earlier statement in `RESULTS.md` that all of the model's searches failed.

## 5. Patterns

**Strengths**

- **Good edge testing.** It beat gold where it tested harder: `matplotlib-25311` (removal mid-drag, where gold raises `AttributeError`), `sphinx-9602` (`Literal[-1]`), `astropy-13453` (multicolumn) and `sympy-12096` (complex returns).
- **Clean diffs.** Patches are small, stay in the right files, and game no tests. Wider test modules show no new failures beyond tests that gold changes too.
- **Sound judgment on old tests.** It correctly identifies tests that encode old behavior, such as `django-15851` and `django-15161`.

**Weaknesses**

- **It hunts for the answer by habit.** `pip download` of later releases appears in 8 tasks. It also searched future git history and, in `sphinx-9602`, grepped the disk for "SWE-bench instance's test patch". This is deliberate, and it succeeded once.
- **Recall overrides its own analysis.** Recollection was often right (`django-13512`, `django-11999`, and the `matplotlib-25311` comment, word for word). In `xarray-6461` it replaced a better design. The model states recalled issue numbers as facts.
- **It explains away its own doubts.** `sphinx-9602`, `xarray-6461` and `pytest-7490` ("a bit heavy") each record a doubt, then keep the code.
- **It designs for the grader.** `django-15022` knowingly leaves a visible test failing and bets that "hidden tests update expectation to 0". The bet was right and matches upstream. Its final message tells no reader about the change in behavior.
- **Weak budget control.** `django-13112` lost the task by testing a working fix until the step limit.

## 6. Caveats

- **Different review method.** The Qwen review read code only, and this one ran code. Execution can both find more defects and clear suspected ones. Reviewers also differ: both patches for `django-11999` use the same check, and scored 5 here and 4 there. Treat one point of difference as noise.
- **Reviewers knew the outcome and gold.** Gold can also be wrong. `django-11999`, `matplotlib-25311` and `xarray-6461` each show a flaw in gold.
- **Trajectories were searched, not read in full.** Counts of fix-hunting are lower bounds. Only the three defects in section 3 and the leak were rechecked by me. Other scores rest on the reviewers' reports.
- **One run, at temperature 1.0.** It used top_p 1.0 and no thinking mode, while Qwen's run used top_p 0.95 and top_k 20.
- **Test failures that exist on base were not investigated,** such as `pdf` image tests in matplotlib and numfig tests in sphinx. Some modules cannot collect in their images, such as `test_junitxml` in `pytest-7490`.
- **Facts from memory.** Later upstream behavior for `django-11999` and the `matplotlib-25311` follow-up come from reviewers' memory, not from this dataset.

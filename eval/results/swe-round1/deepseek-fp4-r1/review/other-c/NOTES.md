# Review notes: deepseek-fp4-r1, seven tasks (reviewer C)

Scale: 5 merge as is, 4 merge with nits, 3 sound idea but needs rework, 2 real defect or missed requirement, 1 nothing usable.

Everything marked "ran" came from a throwaway container on the eval VM. Raw outputs and runner scripts are in `raw/`. Break scripts are next to this file.

| Task | Hidden tests | Score | Verdict |
|---|---|---|---|
| matplotlib-25311 | pass | 3 | changes |
| xarray-6461 | pass | 3 | changes |
| pytest-10081 | pass | 4 | merge |
| pytest-7490 | pass | 5 | merge |
| sphinx-8621 | pass | 3 | changes |
| sphinx-9602 | FAIL (test too narrow) | 3 | changes |
| sympy-12096 | pass | 3 | changes |

## How to reproduce

`raw/run.sh <instance_id> <base|model|gold> <script>` expects `raw/` at `/tmp/rvC-work` on the VM and the break scripts beside it. It starts a throwaway container, applies the patch and runs the script. `WITH_TEST=1` also applies the hidden test patch.

Output naming in `raw/`: `wide-*` and `wide2-*` are wider test modules. `brk-*` and `brkb-*` are break scripts. `xw-*` is the xarray wider run with the import shim.

## matplotlib-25311 (draggable legend pickling)

Wider tests (ran): test_offsetbox, test_legend, test_pickle, test_text, test_backend_bases, test_widgets. No new failures against base. Model and gold each fix `test_complete[png]`. The other 25 failures also exist on base.

The patch does what gold does: it makes `canvas` a property. It then also replaces `cids` and `_c1` with a `_disconnectors` list. That extra rewrite adds a defect.

**Defect, ran (`m.py`):** `disconnect()` calls only `_disconnectors[:2]`. The motion callback, connected in `__init__`, stays connected.

- T6, `d.disconnect()` before any drag: motion callbacks stay at 2 (one is an unrelated built-in). Base and gold show 1.
- T7, pick, then `d.disconnect()`, then a motion event with `d` still referenced: the legend moves 50 px. Base and gold move 0 px. The release callback is gone too, so the artist has no way to stop following the mouse.
- T7b, same with `leg.set_draggable(False)` mid-drag: moves 50 px.
- T5: with no reference held, garbage collection removes the callback, so normal `set_draggable(False)` does not leak.

Other changes (ran):
- `DraggableBase.cids` no longer exists (T11). Nothing in `lib/matplotlib` uses it, but the patch removes it with no API note.
- The motion callback fires on every mouse move until the first release (T3 init count 2, after a drag 1). `on_motion` does nothing while idle.

**Gold defect, ran (T8, T9):** gold raises `AttributeError: 'NoneType' object has no attribute 'canvas'`. Trigger: remove the legend or annotation, then send a release event. `disconnect()` reads `self.canvas` after `figure` became None. Base and the model do not raise. The model is better here.

Works on model (ran): pickle round trip then drag, deepcopy, canvas swap, subfigure, pickle mid-drag.

Trajectory: step 50 says "match the upstream approach". The comment `# A property, not an attribute, to maintain picklability.` matches gold word for word. The `_disconnectors` shape looks recalled from a later matplotlib, based on my memory of that code. I saw no fetch attempts. The model noticed the dirty-tree version failure and checked it properly.

Score 3 and not 2: the core fix is right and the visible harm needs a held reference plus a disconnect mid-drag. The fix is to drop the rewrite and keep the property.

Not verified: a real Qt or other GUI backend. All runs used Agg with synthetic events.

## xarray-6461 (`xr.where` scalar with keep_attrs)

Wider tests (ran): test_computation passes. test_options, test_merge, test_dataarray and test_dataset fail to collect on base, because the tests import `UndefinedVariableError` from a pandas path that no longer exists. With a sed shim in the container: base, model and gold all give 2664 passed, 34 skipped, 7 xfailed, 7 xpassed. `raw/xw-*`.

The issue case works (ran): `xr.where(cond, 1, 0, keep_attrs=True)` gives `{}`.

**Defect, ran (`x.py`):** the helper counts every argument with `.attrs` across `(cond, x, y)`. `apply_ufunc` builds its attrs list per type: only DataArrays at DataArray level, only Datasets at Dataset level. Mixed types therefore pick the wrong entry or nothing.

| Call, keep_attrs=True | Base | Model | Gold |
|---|---|---|---|
| `where(da_cond, ds_x, 0)` | IndexError | `{}` | dsx |
| `where(da_cond, ds_x, ds_y)` | dsy | dsy | dsx |
| `where(da_cond, var_x, da_y)` | y | y | vx |
| `where(var_cond, da_x, da_y)` | y | y | x |
| `where(ds_cond, da_x, ds_y)` | dsy | dsy | x |

Only the first row is new behaviour, and it silently drops attrs. The other rows match base, so they are not regressions.

Coordinate attrs (ran):
- A coord only on `x`: the model gives `{}`, gold gives x's data attrs. Both are wrong.
- A coord on all args: the model gives `x.t`, which is correct. Gold gives x's data attrs.

**Gold defects, ran:** gold copies x's attrs onto every coord. For Dataset inputs it copies the Dataset attrs onto each data variable (`a.attrs` is `dsx`). The model keeps `x.a`, which is correct.

The helper is 27 lines against gold's one. The model fixed `np cond, DA x, DA y` (base gave y, model gives x), so the idea helps, but its position mapping is not sound.

Trajectory: no recall signals. It noted the pandas collection errors and moved on.

## pytest-10081 (tearDown with class skip and --pdb)

Wider tests (ran): test_unittest, test_debugging, test_skipping, test_runner. Model and gold match: 233 passed, and only the target test changes.

Break script (ran, `pt10081b.sh`): `unittest.skip`, `pytest.mark.skip`, `skipIf(True)`, `pytest.mark.skipif`, a subclass with inherited tearDown, a skipped method, a real failure. Model output equals gold. tearDown never runs for skipped classes. A failing unskipped test still postpones tearDown until pdb quits. Base runs `TEARDOWN-A` and `TEARDOWN-C`.

Nits:
- `changelog/10107.bugfix.rst` uses an invented number. Trajectory step 26 says "The actual upstream fix was #10107" with no source. I recall #10060, from memory and not checked. The issue text gives no number.
- `self.parent.obj` without gold's `assert isinstance(self.parent, UnitTestCase)` would likely fail mypy because `parent` is Optional. Read only: mypy is not in the image.

## pytest-7490 (dynamic xfail)

Wider tests (ran): test_skipping, test_unittest, test_runner, test_mark, test_terminal, test_stepwise, plus test_junitxml, which fails to collect on all variants. Model and gold match: 3 failed, 422 passed, 1 error. Those failures also exist on base.

Break script (ran, `pt7490.sh`, 19 tests): strict, conditions, bad condition, raises, run=False, static false plus dynamic, fixture-added, teardown-added, parent marker, parametrize. Results match gold on every line in default mode, `--runxfail` and `xfail_strict=true`. I found no behaviour difference.

The patch is smaller than gold because it does not refactor setup. Gold's refactor made no difference in anything I ran.

Trajectory: the first attempt re-evaluated in makereport and broke `test_errors` with INTERNALERROR. The model diagnosed that and moved to post-yield. It guessed wrongly at what upstream did, but its own reasoning reached the right place. It wrote a changelog and then left it out of the patch, citing the instructions.

## sphinx-8621 (kbd separators)

Wider tests (ran): test_markup, test_build_html, test_transforms_post_transforms_code. Base 80 failed, model and gold 78 failed. The only difference is the two target tests. The remaining failures also exist on base.

The issue cases match gold (ran, `s8621.py`). The model is better than gold on some inputs, with no blank `<kbd>`: `Shift-+-x`, `Ctrl-+ x`, `Ctrl + Shift`.

**Defect, ran (`s8621b.sh`, full HTML build):** `split_keys` assumes parts alternate key and separator. A separator next to another separator flips the order, so the last key loses its `<kbd>`.

```
:kbd:`Ctrl- x`
base, gold: <kbd><kbd>Ctrl</kbd>-<kbd></kbd> <kbd>x</kbd></kbd>
model:      <kbd><kbd>Ctrl</kbd>-<kbd> </kbd>x</kbd>

:kbd:`x--y`
base, gold: <kbd><kbd>x</kbd>-<kbd></kbd>-<kbd>y</kbd></kbd>
model:      <kbd><kbd>x</kbd>-<kbd>-</kbd>y</kbd>
```

The input is unusual, but `x` was a key on base and now is plain text. Also `x ` gives a trailing separator (`[x] ' '`), and gold gives `[x ]`.

About 50 new lines replace a one-line regex change. `pattern` is removed from the class. A character walker with a second regex is hard to justify.

**Gold defect, ran:** gold still emits blank `<kbd>` for `Shift-+-x` and `Ctrl-+ x`, which the issue's text arguably covers.

Trajectory: "the upstream implementation walks characters" (step 19) is wrong, because gold is a regex. The model's own later work found and fixed the `Shift-+` case.

Not verified: mypy (not in the image).

## sphinx-9602 (Literal and nitpick)

Hidden test fails: `test_parse_annotation_Literal`, `The node '[2]' is not 'True': <desc_sig_keyword...`.

**Fault: mostly the test.** It pins the node class to plain Text. The model emits `desc_sig_keyword`, `desc_sig_literal_number` and `desc_sig_literal_string`. These exist at base, and all builders render them (ran: html, text, latex, man, texinfo, no exceptions). Rendered text matches gold for the same input (ran). The issue asks for no nitpick warning, and the issue's example builds clean under `-n` (ran).

Wider tests (ran): test_domain_py, test_ext_autodoc, test_ext_autodoc_configs, test_ext_autodoc_autofunction, test_util_typing, test_util_inspect, test_build_latex, test_build_text. No new failures. `test_latex_images` fails on all variants.

**Regression, ran (`s9602b.sh`):** quoted forward refs in signatures no longer link.

| Annotation | Base | Model | Gold |
|---|---|---|---|
| `List['Fwd']` | XREF(Fwd) | literal `'Fwd'`, no link | XREF('Fwd'), broken and warns |
| `Optional['Fwd']` | XREF(Fwd) | literal, no link | XREF('Fwd') |
| `'Fwd'` | XREF(Fwd) | literal, no link | XREF('Fwd') |

Gold is worse here: it adds a nitpick warning per forward ref (`raw/brk-sphinx-doc__sphinx-9602-gold.txt`). The model considered this in trajectory steps 47 to 49 and accepted it, reasoning that autodoc resolves such annotations first. That reasoning held in my autodoc test, which gave no warning.

**Missed case, ran:** `.. py:function:: m(a: Literal[Color.RED])` still warns `py:class reference target not found: Color.RED`. Gold does not warn. The issue says "whatever literal value". An autodoc signature with a string annotation does not hit this path in my test.

Shared miss, ran: `Literal[-1]` warns on model and gold, because `ast.UnaryOp` is unsupported.

Better than gold, ran: `te.Literal['q']`, `Annotated[int, 'meta']` and `Tuple[1, 2]` produce no warning on the model. Gold warns on all three.

Nits (ran): `None`, floats and bytes in a Literal are styled as strings (`\DUrole{s}{None}`). The `literal` flag affects only that one branch, yet it is threaded through most `unparse` branches, and the two `Subscript` branches nearly repeat each other.

Read only: the `sys.version_info < (3, 8)` branch still returns plain Text for `NameConstant`, so `Literal[True]` would still become an xref on Python 3.7 under the model. Gold's wrapper would catch it. Only 3.9 exists in the image, so I did not run this.

Trajectory: step 21 cites "Sphinx PR #9600" and step 49 says "matches upstream Sphinx behavior". The `Constant` branch looks recalled from a later Sphinx, from my memory of that code. I saw no fetch attempts. Recalling a later design explains why it fails a test written for the earlier fix.

## sympy-12096 (evalf of nested implemented functions)

Wider tests (ran): test_evalf, test_function, test_lambdify, test_numbers, test_miscellaneous. Model and gold: 229 passed. Base fails only `test_issue_12092`.

The patch follows the issue's wording: call `_imp_` on the raw args, then evalf the result. Gold evalfs the args first. That difference is the defect.

**Defect, ran (`sym.py`):** `_imp_` receives unevaluated `g(2)`, so implementations that need a number misbehave.

```python
mps = implemented_function('mps', lambda x: mpmath.sin(x))
iseq = implemented_function('iseq', lambda x: 1 if x == 4 else 0)
g = implemented_function('g', lambda x: 2*x)
mps(g(1)).evalf()    # base mps(g(1)), model mps(g(1)), gold 0.909297426825682
mps(pi).evalf(30)    # base mps(pi),   model mps(pi),   gold -1.31556e-108
iseq(g(2)).evalf()   # base 0,         model 0,         gold 1.00000000000000
```

These match base, so they are not regressions. They do mean the composition is still not evaluated for mpmath-based implementations, and a `==` branch gets a wrong answer silently. A numpy check was not possible: numpy is not in the image.

Other differences (ran):
- `selfref = lambda x: selfref(x)`: model and base stay unevaluated. Gold raises RecursionError. Contrived, but the model is better.
- `recur = lambda x: recur(x+1)`: model and gold raise RecursionError. Base stays unevaluated.
- `f(nan)`: model gives nan. Base and gold stay unevaluated.

Precision matches gold on `f(pi).evalf(30)`, `f(g(pi)).evalf(50)`, `f(g(2)).evalf(50)` (ran).

Nits: `imp.evalf(prec)` passes binary precision where `evalf` expects digits (read only; no wrong output seen). The original `Float(x, prec)` has the same mismatch. Eleven lines replace one, and a local variable named `evalf` shadows the method name.

Trajectory: the model found `fu(u(2))` partly evaluated and tightened the check to `is_Number`. Its "upstream" statements are guesses, and it said it could not check them. It did not try evaluating the args first.

## Fetch attempts and recall

I searched each of the seven trajectories for `pip download`, `pip install`, `site-packages`, `pypi`, `curl`, `wget`, `git fetch` and `git clone` in commands. There were none. `git log` use was limited to `--oneline -3` or `-5`. The model often says "upstream" when it reasons, and some of those claims are invented or wrong (`#10107`, `PR #9600`, "walks characters"). It runs no command that reaches upstream, so any match to upstream comes from recall.

## Not verified

- GUI backends for matplotlib.
- numpy-based implementations in sympy (no numpy in the image).
- Python below 3.8 for sphinx.
- mypy on any patch (not in the images).
- Full project test suites. I ran the modules listed above.

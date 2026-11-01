mkdir -p /tmp/w && cd /tmp/w
cat > test_a.py <<'PY'
import pytest
COUNT={"n":0}
def test_dyn_fail(request):
    request.node.add_marker(pytest.mark.xfail(reason="r")); assert 0
def test_dyn_pass(request):
    request.node.add_marker(pytest.mark.xfail(reason="r"))
def test_dyn_strict_pass(request):
    request.node.add_marker(pytest.mark.xfail(reason="r",strict=True))
def test_dyn_cond_false(request):
    request.node.add_marker(pytest.mark.xfail(False, reason="r")); assert 0
def test_dyn_raises_mismatch(request):
    request.node.add_marker(pytest.mark.xfail(reason="r",raises=ValueError)); assert 0
def test_dyn_run_false(request):
    request.node.add_marker(pytest.mark.xfail(reason="r",run=False)); assert 0
def test_dyn_invalid_pass(request):
    request.node.add_marker(pytest.mark.xfail("syntax error here",reason="r"))
def test_dyn_invalid_fail(request):
    request.node.add_marker(pytest.mark.xfail("syntax error here",reason="r")); assert 0
@pytest.fixture
def setup_mark_fail(request):
    request.node.add_marker(pytest.mark.xfail(reason="r")); raise RuntimeError("boom")
def test_setup_mark_fail(setup_mark_fail): pass
@pytest.fixture
def setup_mark(request):
    request.node.add_marker(pytest.mark.xfail(reason="r"))
def test_setup_mark_then_fail(setup_mark): assert 0
@pytest.fixture
def td_mark(request):
    yield
    request.node.add_marker(pytest.mark.xfail(reason="r"))
    raise RuntimeError("td boom")
def test_teardown_mark(td_mark): pass
@pytest.fixture
def td_mark_after_fail(request):
    yield
    request.node.add_marker(pytest.mark.xfail(reason="r"))
def test_teardown_mark_call_fail(td_mark_after_fail): assert 0
@pytest.fixture
def td_invalid(request):
    yield
    request.node.add_marker(pytest.mark.xfail("syntax error here",reason="r"))
def test_teardown_invalid(td_invalid): pass
@pytest.mark.xfail("syntax error here")
def test_static_invalid(): pass
def test_dyn_skip_after_mark(request):
    request.node.add_marker(pytest.mark.xfail(reason="r")); pytest.skip("s")
def test_dyn_invalid_skip(request):
    request.node.add_marker(pytest.mark.xfail("syntax error here",reason="r")); pytest.skip("s")
@pytest.mark.xfail("bump()", reason="flip")
def test_cond_counted(): pass
PY
cat > conftest.py <<'PY'
import builtins
n={"v":0}
def bump():
    n["v"]+=1; print("bump",n["v"]); return False
def pytest_markeval_namespace(): return {}
builtins.bump=bump
def pytest_sessionfinish(): print("\nCOND EVALS",n["v"])
PY
sed -i '/pytest_markeval_namespace/d' conftest.py
python -m pytest test_a.py -p no:cacheprovider -q -rA --tb=line -s 2>&1 | grep -E "^(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)|COND EVALS| passed| failed"
echo --runxfail; python -m pytest test_a.py -p no:cacheprovider -q -rA --tb=no --runxfail 2>&1 | grep -E "^(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)| passed| failed"

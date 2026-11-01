mkdir -p /tmp/t && cd /tmp/t
cat > conftest.py <<'P'
import pytest
@pytest.fixture
def addx(request):
    request.node.add_marker(pytest.mark.xfail(reason="fx"))
@pytest.fixture
def tdx(request):
    yield
    request.node.add_marker(pytest.mark.xfail(reason="td"))
P
cat > test_b.py <<'P'
import pytest, unittest
def test_issue(request):
    request.node.add_marker(pytest.mark.xfail(reason="xfail"))
    assert 0
def test_pass_dyn(request):
    request.node.add_marker(pytest.mark.xfail(reason="xfail"))
def test_strict(request):
    request.node.add_marker(pytest.mark.xfail(reason="xfail",strict=True))
def test_cond_true(request):
    request.node.add_marker(pytest.mark.xfail(True,reason="c"))
    assert 0
def test_cond_false(request):
    request.node.add_marker(pytest.mark.xfail(False,reason="c"))
    assert 0
def test_cond_str(request):
    request.node.add_marker(pytest.mark.xfail("1==1",reason="c"))
    assert 0
def test_cond_bad(request):
    request.node.add_marker(pytest.mark.xfail("syntax err(",reason="c"))
    assert 0
def test_raises_match(request):
    request.node.add_marker(pytest.mark.xfail(raises=ValueError))
    raise ValueError
def test_raises_mismatch(request):
    request.node.add_marker(pytest.mark.xfail(raises=ValueError))
    raise TypeError
def test_run_false(request):
    request.node.add_marker(pytest.mark.xfail(run=False,reason="n"))
    assert 0
@pytest.mark.xfail(False,reason="static false")
def test_static_false_plus_dyn(request):
    request.node.add_marker(pytest.mark.xfail(reason="dyn"))
    assert 0
@pytest.mark.xfail(reason="static")
def test_static(request):
    assert 0
def test_fixture(addx): assert 0
def test_teardown_mark(tdx): assert 0
class T(unittest.TestCase):
    def test_u(self):
        pass
@pytest.mark.parametrize("a",[1,2])
def test_param(request,a):
    if a==1: request.node.add_marker(pytest.mark.xfail(reason="p"))
    assert 0
def test_marker_on_parent(request):
    request.node.parent.add_marker(pytest.mark.xfail(reason="parent"))
    assert 0
def test_next_inherits():
    assert 0
P
F='^(PASSED|FAILED|XFAIL|XPASS|ERROR|SKIPPED)|passed|failed'
echo ---- default; python -m pytest -q -p no:cacheprovider --tb=no -rA test_b.py 2>&1 | grep -E "$F" | sed 's/ - .*//; s/ in [0-9.]*s.*//' | sort
echo ---- runxfail; python -m pytest -q -p no:cacheprovider --tb=no -rA --runxfail test_b.py 2>&1 | grep -E "$F" | sed 's/ - .*//; s/ in [0-9.]*s.*//' | sort
echo ---- strict-ini; python -m pytest -q -p no:cacheprovider --tb=no -rA -o xfail_strict=true test_b.py 2>&1 | grep -E 'test_pass_dyn|passed|failed' | sed 's/ - .*//; s/ in [0-9.]*s.*//' | sort

mkdir -p /tmp/t && cd /tmp/t
cat > test_a.py <<'P'
import unittest, pytest
@unittest.skip("hello")
class A(unittest.TestCase):
    def setUp(self): print("SETUP-A")
    def test_one(self): pass
    def tearDown(self): print("TEARDOWN-A"); xxx
@pytest.mark.skip(reason="m")
class B(unittest.TestCase):
    def setUp(self): print("SETUP-B")
    def test_one(self): pass
    def tearDown(self): print("TEARDOWN-B"); xxx
class Base(unittest.TestCase):
    def tearDown(self): print("TEARDOWN-Base")
@unittest.skip("sub")
class Sub(Base):
    def test_one(self): pass
class M(unittest.TestCase):
    @unittest.skip("func")
    def test_f(self): pass
    def tearDown(self): print("TEARDOWN-M-f"); xxx
class Fail(unittest.TestCase):
    def test_x(self): assert 0
    def tearDown(self): print("TEARDOWN-Fail")
@unittest.skipIf(True,"c")
class C(unittest.TestCase):
    def test_x(self): pass
    def tearDown(self): print("TEARDOWN-C"); xxx
@unittest.skipIf(False,"c")
class D(unittest.TestCase):
    def test_x(self): pass
    def tearDown(self): print("TEARDOWN-D")
P
printf 'q\nq\nq\nq\nq\nq\nq\nq\nq\nq\n' | python -m pytest --pdb -s -q -p no:cacheprovider test_a.py 2>&1 | grep -E 'TEARDOWN|SETUP|passed|failed|skipped|NameError' | sed 's/ in [0-9.]*s.*//' | sort | uniq -c
cd /testbed; python -m mypy --version 2>&1 | head -1
python -m mypy src/_pytest/unittest.py 2>&1 | tail -5

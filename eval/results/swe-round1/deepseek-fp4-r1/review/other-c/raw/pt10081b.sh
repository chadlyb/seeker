mkdir -p /tmp/t && cd /tmp/t
cat > test_a.py <<'P'
import unittest, pytest
@unittest.skip("hello")
class A(unittest.TestCase):
    def setUp(self): print("SETUP-A")
    def test_one(self): pass
    def tearDown(self): print("TEARDOWN-A")
@pytest.mark.skip(reason="m")
class B(unittest.TestCase):
    def setUp(self): print("SETUP-B")
    def test_one(self): pass
    def tearDown(self): print("TEARDOWN-B")
class Base(unittest.TestCase):
    def tearDown(self): print("TEARDOWN-Base")
@unittest.skip("sub")
class Sub(Base):
    def test_one(self): pass
class M(unittest.TestCase):
    @unittest.skip("func")
    def test_f(self): pass
    def tearDown(self): print("TEARDOWN-M-f")
@unittest.skipIf(True,"c")
class C(unittest.TestCase):
    def test_x(self): pass
    def tearDown(self): print("TEARDOWN-C")
@unittest.skipIf(False,"c")
class D(unittest.TestCase):
    def test_x(self): pass
    def tearDown(self): print("TEARDOWN-D-notskipped")
@pytest.mark.skipif(True,reason="c")
class G(unittest.TestCase):
    def test_x(self): pass
    def tearDown(self): print("TEARDOWN-G")
class Fail(unittest.TestCase):
    def test_x(self): self.v=1; assert 0
    def tearDown(self): print("TEARDOWN-Fail-postponed-until-pdb-quit")
P
printf 'q\nq\nq\n' | python -m pytest --pdb -s -q -p no:cacheprovider test_a.py 2>&1 | grep -E 'TEARDOWN|SETUP|passed|failed|skipped' | sed 's/ in [0-9.]*s.*//'

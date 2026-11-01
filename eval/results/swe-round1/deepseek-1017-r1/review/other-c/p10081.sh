mkdir -p /tmp/w && cd /tmp/w
cat > test_u.py <<'PY'
import unittest
@unittest.skip("hello")
class A(unittest.TestCase):
    def setUp(self): xxx
    def test_one(self): pass
    def tearDown(self): xxx
class B(A):
    pass
class C(unittest.TestCase):
    __unittest_skip__ = True
    __unittest_skip_why__ = "w"
    def test_c(self): pass
    def tearDown(self): xxx
class D(unittest.TestCase):
    @unittest.skip("x")
    def test_d(self): pass
    def tearDown(self): xxx
class E(unittest.TestCase):
    def test_e(self): pass
    def tearDown(self): self.flag = 1
PY
python -m pytest test_u.py --pdb -q -p no:cacheprovider </dev/null 2>&1 | tail -6

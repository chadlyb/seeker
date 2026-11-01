#!/bin/bash
# Runs in the 11999 container. Replaces hasattr with an own-class check and repeats the scenarios and tests.
source /opt/miniconda3/bin/activate testbed
cd /testbed
git apply /tmp/rv/patches/django__django-11999.diff
sed -i "s/and not hasattr(cls, 'get_%s_display' % self.name):/and 'get_%s_display' % self.name not in cls.__dict__:/" django/db/models/fields/__init__.py
git diff | grep '^[-+] '
git apply /tmp/rv/gold/django__django-11999.test.diff
(cd /tmp && PYTHONPATH=/testbed python /tmp/rv/scripts/t11999.py 2>&1)
cd tests && python runtests.py --settings=test_sqlite --parallel 4 model_fields model_inheritance model_forms 2>&1 | grep -E '^(FAIL|ERROR):|^Ran |^OK|^FAILED'

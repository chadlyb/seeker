run() { # num modules...
  n=$1; shift
  echo "##### $n modules: $*"
  ssh -n linuxvm-agent "timeout 900 docker run --rm --network none -v ~/eval/review-ds1/diffs:/d:ro swebench/sweb.eval.x86_64.django_1776_django-$n:latest bash -c 'cd /testbed && source /opt/miniconda3/bin/activate testbed && P=\$(git rev-parse HEAD); echo HEAD \$P; python --version; timeout 400 ./tests/runtests.py --parallel 4 $* 2>&1 | grep -E \"^(Ran |OK|FAILED|ERROR:|FAIL:)\" | sed s/^/BASE:/; git apply /d/django__django-$n.deepseek.diff && git status --short && timeout 400 ./tests/runtests.py --parallel 4 $* 2>&1 | grep -E \"^(Ran |OK|FAILED|ERROR:|FAIL:)\" | sed s/^/PATCH:/'"
}
case $1 in
A) run 11299 constraints queries migrations schema expressions
   run 11740 migrations contenttypes_tests
   run 11999 model_fields model_regress model_inheritance model_forms admin_utils ;;
B) run 13512 admin_utils forms_tests.field_tests.test_jsonfield model_fields postgres_tests admin_widgets
   run 14787 utils_tests.test_decorators decorators auth_tests.test_decorators view_tests middleware_exceptions
   run 15022 admin_changelist admin_views ;;
esac

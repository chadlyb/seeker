#!/bin/bash
# Local helper. Runs each task's wider test modules (hidden tests applied) in base, patch and gold.
cd "$(dirname "$0")/.."
run() { # id labels
  for m in base patch gold; do
    tar -cf - patches gold scripts | ssh linuxvm-agent "docker run --rm --network none -i --name rvA-$1-$m swebench/sweb.eval.x86_64.django_1776_$(echo $1 | tr -d ' '):latest bash -c 'mkdir -p /tmp/rv && tar x -C /tmp/rv && bash /tmp/rv/scripts/driver.sh $1 $m 1 \"$2\"'" > raw/wider-$1-$m.txt 2>&1
  done
}
( run django-11740 "migrations migrate_signals migration_test_data_persistence swappable_models contenttypes_tests"
  run django-11999 "model_fields model_inheritance model_forms admin_utils model_regress modeladmin"
  run django-14787 "decorators utils_tests auth_tests generic_views view_tests" ) &
( run django-13112 "apps migrations app_loading contenttypes_tests auth_tests check_framework model_options invalid_models_tests admin_scripts proxy_model_inheritance"
  run django-13512 "admin_utils forms_tests.field_tests model_fields admin_views admin_widgets"
  run django-15022 "admin_changelist admin_views admin_filters modeladmin admin_utils" ) &
wait
echo done

#!/bin/bash
# Make Harbor task copies that seed Qwen's code in the image and add DeepSeek's review to the instruction.
set -eu
team=$HOME/eval/review-go/team
out=$HOME/eval/custom-tasks-run/team
mkdir -p "$out"
for t in rowql tinyvm-interp; do
  rm -rf "$out/$t"; cp -r "$HOME/eval/custom-tasks-run/go/$t" "$out/$t"
  ctx=$(mktemp -d); cp -r "$team/code/$t" "$ctx/code"
  printf 'FROM custom-go/%s:run\nCOPY code/ /app/\n' "$t" > "$ctx/Dockerfile"
  tar -C "$ctx" -cf - . | docker build -q -t "custom-go/team-$t:run" - ; rm -rf "$ctx"
  sed -i "s#custom-go/$t:run#custom-go/team-$t:run#; s#custom-go/$t\"#custom-go/team-$t\"#" "$out/$t/task.toml"
  review=$team/deepseek-review/$t.final.md; [ -e "$review" ] || review=$team/deepseek-review/$t.tail.md
  { cat "$HOME/eval/custom-tasks-run/go/$t/instruction.md"
    printf '\n\n## Current state\n\nAn engineer already wrote a solution, and it is in /app. A reviewer who could not run anything read it and reported the defects below. The reviewer may be wrong.\n\nFor each reported defect, check it against the specification above and test it. Fix the real ones with small changes, leave correct behavior alone, and leave no extra files behind.\n\n<review>\n'
    cat "$review"; printf '\n</review>\n'; } > "$out/$t/instruction.md"
done
grep -E 'docker_image|^name' "$out/rowql/task.toml" "$out/tinyvm-interp/task.toml"

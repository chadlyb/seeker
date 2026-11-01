b=$(base64 -w0 "C:/Users/Rewt/AppData/Local/Temp/claude/C--Users-Rewt-Documents-ai/f1b76bb4-3bd2-4d0d-9e88-47879d50eeb5/scratchpad/r2/traj.py")
ssh linuxvm-agent "python3 -c \"import base64;exec(base64.b64decode('$b'))\" $2 $3" < "C:/Users/Rewt/Documents/ai/local-llm-eval/eval/results/swe-round1/deepseek-1017-r1/django__django-$1/django__django-$1.traj.json"

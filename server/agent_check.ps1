# An agent-shaped session against dsserve over HTTP (through the SSH tunnel on 127.0.0.1:8041).
# The model gets two read-only tools over a fixed set of repo files and works until it answers.
# Logs each request's timing and token use.
param([string]$Url = 'http://127.0.0.1:8041/v1/chat/completions', [int]$MaxRounds = 12, [string]$Out = "$PSScriptRoot\agent_test.jsonl")

$root = 'D:\src\chadlyb\deepseek-mac'
$files = @('server/native_llm.py', 'server/dsserve.py', 'native/src/dsnative.h', 'native/src/dsnative.c', 'native/docs/serving.md')

$tools = @(
    @{ type = 'function'; function = @{ name = 'list_files'; description = 'List the files you can read.'; parameters = @{ type = 'object'; properties = @{} } } },
    @{ type = 'function'; function = @{ name = 'read_file'; description = 'Read a file, with line numbers.'; parameters = @{ type = 'object'; properties = @{ path = @{ type = 'string'; description = 'A path from list_files' } }; required = @('path') } } }
)

function Invoke-Tool($name, $argsJson) {
    switch ($name) {
        'list_files' { return ($files -join "`n") }
        'read_file' {
            $p = ($argsJson | ConvertFrom-Json).path
            if ($files -notcontains $p) { return "error: no such file: $p" }
            $i = 0
            return ((Get-Content -LiteralPath (Join-Path $root $p)) | ForEach-Object { $i++; '{0,5}  {1}' -f $i, $_ }) -join "`n"
        }
        default { return "error: no tool $name" }
    }
}

$messages = [System.Collections.ArrayList]@(
    @{ role = 'system'; content = 'You are a coding agent. Use the tools to read code before answering. Cite file:line for each claim.' },
    @{ role = 'user'; content = 'How does the native engine reuse a previous prompt when a new chat request arrives? Trace it from the HTTP request in dsserve.py to the C calls, and name one case where reuse falls back to a snapshot.' }
)
Remove-Item -LiteralPath $Out -ErrorAction SilentlyContinue
for ($round = 1; $round -le $MaxRounds; $round++) {
    $body = @{ model = 'deepseek-v4.1-flash-1017'; messages = $messages; tools = $tools; max_tokens = 4096 } | ConvertTo-Json -Depth 20
    $t = [Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-RestMethod -Uri $Url -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 3600
    $s = $t.Elapsed.TotalSeconds
    $m = $r.choices[0].message
    $calls = @($m.tool_calls | Where-Object { $_ })
    $rec = [ordered]@{ round = $round; seconds = [Math]::Round($s, 2); finish = $r.choices[0].finish_reason; prompt_tokens = $r.usage.prompt_tokens
        cached_tokens = $r.usage.prompt_tokens_details.cached_tokens; completion_tokens = $r.usage.completion_tokens; tool_calls = @($calls | ForEach-Object { "$($_.function.name)($($_.function.arguments))" }) }
    $rec | ConvertTo-Json -Compress | Add-Content -LiteralPath $Out
    $rec | ConvertTo-Json -Compress
    $assistant = @{ role = 'assistant'; content = $m.content }
    if ($calls.Count) { $assistant.tool_calls = $calls }
    [void]$messages.Add($assistant)
    if (-not $calls.Count) {
        "--- answer"
        $m.content
        @{ answer = $m.content } | ConvertTo-Json -Compress | Add-Content -LiteralPath $Out
        break
    }
    foreach ($c in $calls) { [void]$messages.Add(@{ role = 'tool'; tool_call_id = $c.id; content = (Invoke-Tool $c.function.name $c.function.arguments) }) }
}

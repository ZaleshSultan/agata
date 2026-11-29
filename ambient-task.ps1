param(
    [ValidateSet('install','start','stop','restart','status','uninstall')]
    [string] $Action = 'status'
)
$ErrorActionPreference = 'Stop'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$name = 'AGATA-Ambient-' + $identity.User.Value
$python = @((Join-Path $PSScriptRoot '.venv\Scripts\python.exe'),
            (Join-Path (Split-Path -Parent $PSScriptRoot) '.venv\Scripts\python.exe')) |
          Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (!$python) { throw 'AGATA Python environment missing.' }
$pythonw = Join-Path (Split-Path -Parent $python) 'pythonw.exe'
$arguments = '-m ambient serve'
$task = Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction SilentlyContinue
if ($task -and ($task.Actions.Count -ne 1 -or $task.Actions[0].Execute -ne $pythonw -or
                $task.Actions[0].Arguments -ne $arguments -or $task.Actions[0].WorkingDirectory -ne $PSScriptRoot)) {
    throw 'An existing task points to another checkout.'
}
function Stop-Ambient {
    $current = Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction SilentlyContinue
    if ($current -and $current.State -eq 'Running') {
        & $python -m ambient shutdown
        if ($LASTEXITCODE -ne 0) { throw 'Shutdown not acknowledged.' }
        $until = [datetime]::UtcNow.AddSeconds(90)
        while ((Get-ScheduledTask -TaskName $name -TaskPath '\').State -eq 'Running') {
            if ([datetime]::UtcNow -gt $until) { throw 'Worker still completing a claimed action.' }
            Start-Sleep -Milliseconds 250
        }
    }
}
function Start-Ambient {
    Start-ScheduledTask -TaskName $name -TaskPath '\'
    $until = [datetime]::UtcNow.AddSeconds(20)
    do {
        Start-Sleep -Milliseconds 500
        $reply = & $python -m ambient status 2>$null
        if ($LASTEXITCODE -eq 0) { Write-Output $reply; return }
    } while ([datetime]::UtcNow -lt $until)
    throw 'Could not contact the ambient worker.'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    switch ($Action) {
        'install' {
            if (!$task) {
                $run = New-ScheduledTaskAction -Execute $pythonw -Argument $arguments -WorkingDirectory $PSScriptRoot
                $trigger = New-ScheduledTaskTrigger -AtLogOn -User $identity.Name
                $principal = New-ScheduledTaskPrincipal -UserId $identity.Name -LogonType Interactive -RunLevel Limited
                $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([timespan]::Zero) -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 1)
                Register-ScheduledTask -TaskName $name -TaskPath '\' -Action $run -Trigger $trigger -Settings $settings -Principal $principal | Out-Null
            }
        }
        'start' { Start-Ambient }
        'stop' { Stop-Ambient }
        'restart' { Stop-Ambient; Start-Ambient }
        'status' {
            if (!$task) { Write-Output 'Not registered'; return }
            Write-Output $task.State
            if ($task.State -eq 'Running') { & $python -m ambient status }
        }
        'uninstall' {
            Stop-Ambient
            if ($task) { Unregister-ScheduledTask -TaskName $name -TaskPath '\' -Confirm:$false }
        }
    }
} finally { Pop-Location }

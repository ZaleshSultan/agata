param(
    [ValidateSet('plan','install','start','stop','restart','status','uninstall')]
    [string] $Action = 'status',
    [string] $DataHome = $env:AGATA_HOME,
    [switch] $LiveCheckPassed
)
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'Windows Task Scheduler is required.' }
if (!$DataHome) { $DataHome = Join-Path $env:USERPROFILE '.agata-telegram' }
$agataDirectory = [IO.Path]::GetFullPath($DataHome)
if ($agataDirectory.Contains('"') -or ($agataDirectory -eq [IO.Path]::GetPathRoot($agataDirectory))) {
    throw 'Choose a dedicated AGATA_HOME directory.'
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$taskName = 'AGATA-Telegram-' + $identity.User.Value
$localPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$sharedPython = Join-Path (Split-Path -Parent $PSScriptRoot) '.venv/Scripts/python.exe'
$python = @($localPython,$sharedPython) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (!$python) { throw 'Install the AGATA Python environment first.' }
$pythonw = Join-Path (Split-Path -Parent $python) 'pythonw.exe'
if (!(Test-Path -LiteralPath $pythonw -PathType Leaf)) { throw 'pythonw.exe missing from AGATA environment.' }
$argument = '-m telegram_agata.windows_worker serve --data-home "' + $agataDirectory.TrimEnd('\') + '"'

function Get-AgataTask {
    $task = Get-ScheduledTask -TaskPath '\' -TaskName $taskName -ErrorAction SilentlyContinue
    if ($null -ne $task) {
        $actions = @($task.Actions)
        if ($actions.Length -ne 1 -or $actions[0].Execute -ne $pythonw -or
            $actions[0].Arguments -cne $argument -or $actions[0].WorkingDirectory -ne $PSScriptRoot) {
            throw 'Task exists with a different action, checkout or AGATA_HOME. Check its properties in Task Scheduler.'
        }
    }
    return $task
}
function Read-Worker {
    $json = & $python -m telegram_agata.windows_worker status --data-home $agataDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Could not read worker status.' }
    return ($json | ConvertFrom-Json)
}
function Stop-Worker {
    $task = Get-AgataTask
    if ($task -and $task.State -eq 'Queued') { Stop-ScheduledTask -InputObject $task }
    & $python -m telegram_agata.windows_worker stop --data-home $agataDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Graceful stop timed out. Check status before starting another instance.' }
    # The process releases its lock before Task Scheduler has retired the
    # running action. IgnoreNew would silently discard an immediate restart.
    if ($task) {
        $deadline = [DateTime]::UtcNow.AddSeconds(20)
        do {
            $task = Get-AgataTask
            if (!$task -or $task.State -notin @('Running','Queued')) { return }
            Start-Sleep -Milliseconds 200
        } while ([DateTime]::UtcNow -lt $deadline)
        throw 'The worker stopped, but Task Scheduler still owns the previous run.'
    }
}
function Start-Worker {
    $status = Read-Worker
    if ($status.worker_active) { return $status }
    $task = Get-AgataTask
    if ($task) {
        if ($task.State -eq 'Disabled') { throw 'The registered task is disabled.' }
        Start-ScheduledTask -InputObject $task
    } else {
        Start-Process -FilePath $pythonw -ArgumentList $argument -WorkingDirectory $PSScriptRoot -WindowStyle Hidden
    }
    $deadline = [DateTime]::UtcNow.AddSeconds(12)
    do {
        Start-Sleep -Milliseconds 250
        $current = Read-Worker
        if ($current.worker_active) { return $current }
        if ($current.updated_utc -ne $status.updated_utc -and $current.state -in @('session_in_use','setup_required','failed')) {
            throw ('Worker did not start: ' + $current.state)
        }
    } while ([DateTime]::UtcNow -lt $deadline)
    throw 'Worker startup not confirmed. Check status and events.log.'
}
function New-AgataDefinition {
    $runAction = New-ScheduledTaskAction -Execute $pythonw -Argument $argument -WorkingDirectory $PSScriptRoot
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $identity.Name
    $principal = New-ScheduledTaskPrincipal -UserId $identity.Name -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    return New-ScheduledTask -Action $runAction -Trigger $trigger -Principal $principal -Settings $settings -Description 'Private AGATA Telegram assistant at user logon.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    switch ($Action) {
        'plan' {
            $definition = New-AgataDefinition
            [PSCustomObject]@{
                Task=$taskName; Trigger='Current user logon'; Execute=$definition.Actions[0].Execute
                WorkingDirectory=$definition.Actions[0].WorkingDirectory; DataHome=$agataDirectory
                WakeToRun=$definition.Settings.WakeToRun; MultipleInstances=$definition.Settings.MultipleInstances
            }
        }
        'install' {
            if (!$LiveCheckPassed) { throw 'Complete a live owner chat test, then use install -LiveCheckPassed.' }
            if (Get-AgataTask) { Write-Output 'Matching task already installed.'; break }
            Register-ScheduledTask -TaskName $taskName -TaskPath '\' -InputObject (New-AgataDefinition) | Out-Null
            Write-Output 'Installed for future logons. Use start to launch now.'
        }
        'status' {
            $task = Get-AgataTask
            $worker = Read-Worker
            [PSCustomObject]@{
                TaskStatus=if ($task) { $task.State } else { 'NotRegistered' }
                WorkerState=$worker.state; WorkerActive=$worker.worker_active; UpdatedUTC=$worker.updated_utc
            }
        }
        'start' { Start-Worker }
        'stop' { Stop-Worker; Read-Worker }
        'restart' { Stop-Worker; Start-Worker }
        'uninstall' {
            $task = Get-AgataTask
            if ($task) {
                Disable-ScheduledTask -InputObject $task | Out-Null
                Stop-Worker
                Unregister-ScheduledTask -TaskName $taskName -TaskPath '\' -Confirm:$false
            }
            Write-Output 'Autostart removed.'
        }
    }
} finally { Pop-Location }

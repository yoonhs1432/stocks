# 서버 감시 루프 — run.ps1 이 띄운다. 직접 실행할 일은 없다.
#
# 설정 탭의 "업데이트 받기" 를 누르면 서버가 새 코드를 받은 뒤 종료 코드 10 으로 스스로
# 끝난다. 그때 여기서 곧바로 다시 띄운다. **터널(cloudflared·tailscale)은 따로 떠 있어
# 건드리지 않으므로 주소가 바뀌지 않는다** — 폰에서 새로고침만 하면 새 코드가 뜬다.
#
# 서버가 **죽어도** 다시 띄운다. 예전에는 종료 코드 3 이 아니면 루프를 빠져나가서,
# 한 번 죽으면 사람이 PC 앞에 가서 다시 켜기 전까지 폰이 계속 끊겨 있었다.
# 연달아 죽으면(포트를 다른 프로세스가 잡고 있는 등) 간격을 10초 → 최대 60초로 늘린다.
# 멈추고 싶으면 run.ps1 창을 닫거나 작업 스케줄러에서 QuantDashboard 를 중지한다.

# 뒤의 인자들은 시험용이다(가짜 서버·다른 포트로 감시 동작을 확인). 평소엔 기본값 그대로.
param(
    [string]$Py = "py",
    [string]$Script = "server.py",
    [string]$HealthUrl = "http://127.0.0.1:8000/api/health",
    [int]$HealthEvery = 30,     # 초마다 확인
    [int]$HealthGrace = 90,     # 띄운 뒤 이만큼은 확인하지 않는다(켜지는 중)
    [int]$HealthFailMax = 3,    # 연달아 이만큼 실패하면 죽였다 다시 띄운다
    [string]$LogPath = ""
)

Set-Location $PSScriptRoot
$env:QUANT_SUPERVISED = "1"      # 서버는 이 값을 보고 "재시작해 줄 사람이 있다" 고 판단한다

# 언제 왜 다시 떴는지 남긴다 — 숨긴 창으로 돌면 화면으로는 알 길이 없다
$log = if ($LogPath) { $LogPath } else { Join-Path $PSScriptRoot "data\serve-loop.log" }
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
function Note([string]$msg) {
    $line = "{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $msg
    Add-Content -Path $log -Value $line -Encoding UTF8
    Write-Host "  $msg"
}

# 살아 있는데 응답하지 않는 서버도 잡는다. Windows 의 Python 3.12 는 연결이 끊기는
# 순간 accept 가 WinError 64 로 실패하면 듣기 소켓을 닫아 버린다(asyncio
# proactor_events.py 의 sock.close()). 그러면 프로세스는 살아 있는데 8000 포트는
# 아무도 듣지 않아, 끝나기를 기다리는 것만으로는 영영 다시 띄우지 못했다.

function Test-Health {
    try {
        $r = Invoke-WebRequest $HealthUrl -UseBasicParsing -TimeoutSec 10
        return $r.StatusCode -eq 200
    } catch { return $false }
}

# 자식부터 끝낸다(taskkill 을 쓰지 않는다 — 막혀 있는 PC 가 있다)
function Stop-Tree([int]$id) {
    Get-CimInstance Win32_Process -Filter "ParentProcessId=$id" -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Tree $_.ProcessId }
    Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
}

$wait = 10
while ($true) {
    $started = Get-Date
    Note "서버 시작"
    # 같은 창에 로그가 그대로 나오게 -NoNewWindow. Handle 을 한 번 읽어 둬야 ExitCode 가 채워진다
    $proc = Start-Process -FilePath $Py -ArgumentList "`"$Script`"" -NoNewWindow -PassThru
    $null = $proc.Handle
    $fails = 0
    $hung = $false
    while (-not $proc.WaitForExit($HealthEvery * 1000)) {
        if (((Get-Date) - $started).TotalSeconds -lt $HealthGrace) { continue }
        if (Test-Health) { $fails = 0; continue }
        $fails++
        Note "서버가 응답하지 않습니다 ($fails/$HealthFailMax)"
        if ($fails -ge $HealthFailMax) {
            Note "서버가 살아 있지만 응답이 없어 강제로 끝냅니다"
            # py.exe 런처 아래의 python.exe 까지 함께 끝낸다
            Stop-Tree $proc.Id
            $null = $proc.WaitForExit(10000)
            $hung = $true
            break
        }
    }
    $code = $proc.ExitCode
    # 10 = 새 코드를 받았다(server.py RESTART_CODE). 3 은 uvicorn 이 포트를 못 열었을 때라 여기 넣지 않는다
    if (-not $hung -and $code -eq 10) {
        Note "새 코드를 받았습니다. 서버를 다시 띄웁니다"
        $wait = 10
        Start-Sleep -Seconds 1
        continue
    }
    # 한참 잘 돌다 죽은(또는 멈춘) 거면 바로, 띄우자마자 죽기를 반복하면 점점 천천히
    if ($hung -or ((Get-Date) - $started).TotalMinutes -gt 5) { $wait = 10 }
    if ($hung) { Note "멈춘 서버를 끝냈습니다 · ${wait}초 뒤 다시 띄웁니다" }
    else       { Note "서버가 종료 코드 $code 로 멈췄습니다 · ${wait}초 뒤 다시 띄웁니다" }
    Start-Sleep -Seconds $wait
    $wait = [Math]::Min($wait * 2, 60)
}

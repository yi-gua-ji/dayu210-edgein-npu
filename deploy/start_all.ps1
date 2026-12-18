# 一键启动：板端 NPU 服务 + USB 端口转发 + PC 界面
$hdc = 'D:\tools\hdc\toolchains\hdc.exe'

# 多设备时必须用 -t 指定 DAYU210（序列号 c4010b5457 开头）
$targets = & $hdc list targets 2>$null
$serial = ($targets | Where-Object { $_ -like 'c4010b5457*' } | Select-Object -First 1)
if (-not $serial) {
    Write-Host "错误：未检测到 DAYU210（hdc list targets: $($targets -join ', ')）。" -ForegroundColor Red
    Write-Host "请检查：①板子电源 ②USB 线是否插好 ③必要时重启板子" -ForegroundColor Yellow
    pause
    exit 1
}
Write-Host "DAYU210 已连接: $serial" -ForegroundColor Green
$H = @('-t', $serial)

# 启动板端常驻服务（若已运行则跳过）
$running = & $hdc @H shell "ps -ef | grep vision_llm_server | grep -v grep" 2>$null
if (-not $running) {
    Write-Host "启动板端服务（模型加载约 15s）…"
    & $hdc @H shell "cd /data/local/tmp/rkllm-npu && rm -f server.log && nohup ./lib/ld-linux-aarch64.so.1 --library-path /data/local/tmp/rkllm-npu/lib ./vision_llm_server /data/local/tmp/rkllm-npu/vision_512.rknn /data/local/tmp/rkllm-npu/model.rkllm 9000 /data/local/tmp/rkllm-npu/audio.rknn > server.log 2>&1 </dev/null &" | Out-Null
    Start-Sleep 25
    & $hdc @H shell "tail -2 /data/local/tmp/rkllm-npu/server.log"
} else {
    Write-Host "板端服务已在运行"
}

# USB 端口转发
& $hdc @H fport rm tcp:9000 tcp:9000 2>$null | Out-Null
& $hdc @H fport tcp:9000 tcp:9000
Write-Host "端口转发已建立（PC:9000 -> 板:9000）" -ForegroundColor Green

# 启动 PC 界面
python D:\BME\EdgeIN\PC\gui\dayu210_gui.py

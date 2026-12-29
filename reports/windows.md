# Как получить цены выплат на Windows

Для расчёта нужны цены из поля markPrice каждой выплаты. Торговые цены
и свечи маркировки сохраняем отдельно. Запускайте выгрузку там, где Binance
разрешает доступ к публичному API. Не нужны ни права администратора,
ни биржевые ключи. Для закрытого репозитория понадобится обычный доступ
к коду на GitHub.

Откройте PowerShell в корне локальной копии репозитория на ветке main.
Если локальной копии ещё нет, сначала выполните две команды.

```powershell
git clone https://github.com/hertryggr/crypto-futures-alpha.git
Set-Location crypto-futures-alpha
```

Убедитесь, что установлен Python 3.11 или новее. Проверьте ответ API на
одну запись за январь 2024 года. При отказе сервиса остановитесь.

```powershell
py -3 --version
$url = 'https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&startTime=1704067200000&endTime=1704153599999&limit=1'
Invoke-RestMethod -Uri $url | ConvertTo-Json
```

В ответе должны быть symbol, fundingTime, fundingRate и положительная
markPrice. Этот запрос не гарантирует наличия цен за весь период.
Сохраните прежние выгрузки отдельно. Запускайте команды по очереди,
проверяя результат каждой. Активировать окружение и менять политику
исполнения PowerShell не требуется.

```powershell
git pull --ff-only origin main
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts/export_marks.py
if ($LASTEXITCODE -ne 0) { throw "Ошибка выгрузки" }
$files = @(Get-ChildItem .\data\settlements\*.csv)
if ($files.Count -ne 10) { throw "Ожидаются 10 файлов" }
$files | ForEach-Object { "$($_.Name) $(@(Import-Csv $_.FullName).Count)" }
Compress-Archive -Path $files.FullName -DestinationPath .\settlements.zip
```

Ожидаем 3 363 события для SOL и по 3 288 для остальных девяти контрактов.
В каждом CSV нужны time, rate, mark, symbol. Пустое поле mark сохраняем
как пропуск. У всех десяти контрактов первые цены в проверенной выгрузке
появились 31 октября 2023 года в 08:00 UTC. Для расчёта за 2024 год
понадобятся все 10 980 цен.

После выгрузки сверьте ставки и время событий с месячными архивами.
ZIP остаётся на вашем компьютере. Подробности расчёта приведены
в [исследовании выплат](settlement_study.md).

```powershell
.\.venv\Scripts\python.exe scripts/funding_audit.py
.\.venv\Scripts\python.exe scripts/check_rates.py .\settlements.zip
```

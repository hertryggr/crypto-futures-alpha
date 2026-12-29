# Как воспроизвести исследование

Проверено на CPython 3.12. Формально пакет требует Python ≥3.11.
Команды выполняются из корня проекта. Для построения графиков по сохранённым
результатам доступ к бирже не нужен.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,plot,ml]'
python -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
MPLBACKEND=Agg python scripts/plot_final.py
```

## Данные и итоговая оценка

Для повторения расчёта нужны публичные архивы data.binance.vision.
В отдельной пустой директории данных проекта выполните из корня следующие
команды. Сверка SHA-256 выполняется до обработки содержимого.
Версия 2025 года привязана к [списку хешей](audit_2025.json).
Значение null у архива означает HTTP 404 для контрольной суммы.
Ссылки строятся функцией sources в [загрузчике](../scripts/final_data.py).

```bash
python scripts/acquire.py
python scripts/reconcile.py
python scripts/funding_audit.py
python scripts/extend.py
python scripts/final_data.py acquire
python scripts/final_data.py audit
python scripts/final_run.py
```

Это расчёт до выплат. Результаты записываются в data/history/ten.json
и wide.json, при следующем запуске они заменяются. Эталоны хранятся
в [ten_2025.json](ten_2025.json) и [wide_2025.json](wide_2025.json).
Для точного учёта выплат требуется доступ к публичному API fapi.binance.com.
Выгрузка не использует ключи и не перезаписывает существующий файл.

```bash
python scripts/export_2025.py
python scripts/final_run.py funding_2025.zip
```

На Windows можно положить [один файл](../scripts/export_2025.py) рядом с
.venv312 и запустить в PowerShell ` .\.venv312\Scripts\python.exe .\export_2025.py`.
Для расчёта перенесите ZIP в корень проекта без распаковки.
Сверяются события, ставки и цены в порядке контракт, время. Контрольная
сумма самого ZIP зависит от времени упаковки. При расхождении событий
повтор останавливается. Эталоны после выплат — [десятка](net_ten_2025.json)
и [расширение](net_wide_2025.json).

В [Actions](../.github/workflows/final.yml) режим before собирает архивы
и выполняет расчёт до выплат. В закрытом репозитории с авторизованным gh
команда `python scripts/final_marks.py funding_2025.zip` запускает четыре
задачи stage. После их успеха `gh workflow run final.yml --ref main -f mode=adjusted`
проверяет цены и повторяет расчёт. Срок хранения кэша ограничен.
Входы stage содержат только публичные цены, не передавайте через них секреты.
В Git не нужны ни свечи, ни ZIP, ни промежуточные позиции.

## Обозначения в JSON

Ключи 1 и 2 означают задержку исполнения в часах. rows содержит результаты
по каждому правилу. without и full используют удержание, trees — бустинг.
Имена risk и gross с суффиксами обозначают контроли по риску и экспозиции.
Поля с окончанием bp — средние базисные пункты капитала на интервал,
кроме break_even_bp (цена сделки на сторону, корень средней доходности
на [0,100], null при отсутствии корня или сделок). costs хранит среднее
в б. п. и сложную доходность в долях. curve — капитал в конце каждого
наблюдаемого месяца, последняя точка при разрыве соответствует концу
префикса. volatility и drawdown в долях, hhi — средняя сумма квадратов
нормированных абсолютных весов, для денег задан ноль. regime — обычный,
затем высокий риск. intervals — оценка, нижняя и верхняя границы 95%
для 7 дней, затем обе границы для 14 дней. Дефис означает вычитание
контроля справа на общих датах. В gap приведены сценарные потери в долях
капитала на затронутый целевой номинал. Неизвестный вход не подтверждает
открытие позиции. Отсутствие результата обозначено null.

## Исторические расчёты

После подготовки истории десяти контрактов выполните
`python -m crypto_alpha.continuous` и `python -m crypto_alpha.models`.
Для проверки прежних выплат нужны [выгрузка 2022–2024](windows.md)
и [дополнительные цены](coverage.md). Команды для десятки —
`python scripts/check_rates.py settlements.zip` и
`python scripts/replay.py settlements.zip`. Эти ZIP не требуются
итоговым моделям. Графики прежних исследований строят scripts/plot_ic.py
(аргументы reports/pilot.json reports/ic.png), plot_history.py,
plot_models.py, plot_portfolio.py, plot_information.py и show_funding.py.

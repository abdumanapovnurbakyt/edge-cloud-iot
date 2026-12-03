# edge-cloud-iot

[![build](https://github.com/abdumanapovnurbakyt/edge-cloud-iot/actions/workflows/build.yml/badge.svg)](https://github.com/abdumanapovnurbakyt/edge-cloud-iot/actions/workflows/build.yml)

Прототип гибридной Edge-Cloud архитектуры для интеллектуальной обработки данных IoT
с адаптивным распределением вычислений. Магистерская диссертация, ЕНУ им. Л.Н. Гумилёва,
ОП 7M06121 «Инженерия IoT-систем».

## Идея

Система раннего обнаружения лесных и степных пожаров по кадрам с камер в удалённых районах
со слабой связью. Всё оборудование эмулируется программно в Docker.

```
camera-sim ──MQTT──▶ edge-node ──HTTP через Toxiproxy──▶ cloud-node
кадры JPEG           лёгкая модель + политика           крупная модель
                         │
                         ▼
              журнал кадров JSONL, метрики Prometheus
```

Граничный узел запускает лёгкую модель (MobileNetV3-Small, ONNX FP32) и по каждому кадру
решает: принять свой ответ (`ACCEPT_EDGE`) или отправить кадр в облако на «второе мнение»
(`ESCALATE_CLOUD`, модель ConvNeXt-Tiny). Решение принимает адаптивная политика —
контекстный бандит LinUCB, который учится онлайн по уверенности модели, загрузке edge,
состоянию канала и израсходованному бюджету облака.

## Статус

Выполнены этап 0 (каркас), этап 1 (сквозной стенд на заглушках моделей: кадр проходит
путь камера → MQTT → edge → cloud → журнал) и этап 2 (данные D-Fire, обученные edge-
и cloud-модели в ONNX, их предсказания и метрики). План работ — [PLAN.md](PLAN.md),
ход работ — [docs/progress.md](docs/progress.md).

## Структура

| Каталог | Назначение |
| --- | --- |
| `common/` | DTO, сообщения, общие конфиги (чистая Java) |
| `policy/` | Политики распределения: интерфейс, базовые, LinUCB (чистая Java) |
| `simulator/` | Офлайн-симулятор: прогон политик по готовым предсказаниям и трассам сети |
| `camera-sim/` | Эмулятор камер (Spring Boot) |
| `edge-node/` | Граничный узел (Spring Boot + ONNX Runtime + политика) |
| `cloud-node/` | Облачный узел (Spring Boot + ONNX Runtime) |
| `ml/` | Python: подготовка D-Fire, обучение, экспорт в ONNX, оценка моделей |
| `deploy/` | Docker Compose, конфиги Mosquitto, Toxiproxy, Prometheus, Grafana *(этапы 1, 5)* |
| `experiments/` | Сценарии, скрипты запуска, анализ результатов *(этапы 5, 6)* |
| `docs/` | Архитектура, решения, журнал работ и экспериментов |

## Требования

- JDK 21 (переменная `JAVA_HOME` должна указывать на него);
- Docker Desktop с WSL 2 — понадобится с этапа 1;
- Python 3.11 — для `ml/`; для обучения — GPU NVIDIA с CUDA.

Отдельно ставить Maven не нужно: используется Maven Wrapper. При первом запуске он скачает
Maven 3.9.16 в `%USERPROFILE%\.m2\wrapper` и проверит его контрольную сумму SHA-256.

## Команды (PowerShell)

Сборка и все тесты:

```powershell
.\mvnw.cmd -q verify
```

Один модуль вместе с модулями, от которых он зависит:

```powershell
.\mvnw.cmd -q -pl edge-node -am verify
```

Логи тестов не выводятся в консоль, они сохраняются в
`<модуль>\target\surefire-reports\*-output.txt`.

### Стенд в Docker

Smoke-тест: поднимает стенд, ждёт, пока 2 камеры × 50 кадров пройдут через edge и cloud,
проверяет журнал и останавливает контейнеры:

```powershell
.\experiments\smoke-stage1.ps1
```

Результаты прогона — в `experiments\results\stage1-smoke-<дата>\`: журнал `frames.jsonl`,
`run-info.json` (параметры, seed, коммит), `summary.json`, логи контейнеров.

Запуск стенда вручную (журнал пишется в `experiments\results\latest\frames.jsonl`):

```powershell
docker compose -f deploy/docker-compose.yml up --build
```

Основные параметры задаются переменными окружения:

| Переменная | По умолчанию | Смысл |
| --- | --- | --- |
| `CAMERA_COUNT`, `CAMERA_FPS`, `CAMERA_FRAMES` | 2, 5, 50 | камеры, кадров в секунду, кадров на камеру (0 — бесконечно) |
| `CAMERA_SEED` | 42 | seed синтетических кадров и перемешивания |
| `CAMERA_SOURCE`, `DATA_DIR` | `synthetic`, `../data` | `folder` + путь к разбиению D-Fire (папка с `images/` и `labels/`) |
| `EDGE_THRESHOLD` | 0.8 | порог τ политики THRESHOLD |
| `EDGE_LATENCY`, `CLOUD_LATENCY` | 30ms, 100ms | имитация времени инференса заглушками |
| `RESULTS_DIR` | `../experiments/results/latest` | куда edge пишет журнал |

Порты на хосте: MQTT 1883, edge-node 8080, cloud-node 8081
(например, `curl http://localhost:8080/actuator/health`).

## Данные и модели

Датасет [D-Fire](https://github.com/gaiasd/DFireDataset) и веса моделей в репозиторий
не коммитятся (`data/`, `models/*.onnx`). Они хранятся локально, путь задаётся
через конфиг или переменные окружения. В репозитории лежат разбиение
(`ml/splits/manifest.csv`), предсказания моделей по кадрам val и test
(`ml/results/predictions_*.csv`), метрики и описание моделей (`models/manifest.json`).

### Python-часть (`ml/`)

Ожидаемая раскладка данных: `data/D-Fire/{train,test}/{images,labels}` и списки
`data/D-Fire/official-split/dfire_{train,test}.txt`. Окружение (PyTorch с CUDA); вместо
`<python3.11>` подставьте путь к `python.exe` версии 3.11:

```powershell
cd ml
<python3.11> -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Конвейер этапа 2 (команды из каталога `ml`):

```powershell
.venv\Scripts\python.exe -m dfire.prepare
.venv\Scripts\python.exe -m dfire.train configs/edge_mobilenetv3s.yaml
.venv\Scripts\python.exe -m dfire.train configs/cloud_convnext_tiny.yaml
.venv\Scripts\python.exe -m dfire.export_onnx runs/<прогон edge>/best.pt ../models/edge_mobilenetv3s_fp32.onnx
.venv\Scripts\python.exe -m dfire.export_onnx runs/<прогон cloud>/best.pt ../models/cloud_convnext_tiny_fp32.onnx
.venv\Scripts\python.exe -m dfire.quantize ../models/edge_mobilenetv3s_fp32.onnx ../models/edge_mobilenetv3s_int8.onnx
.venv\Scripts\python.exe -m dfire.evaluate
.venv\Scripts\python.exe -m dfire.quantize_study
```

`prepare` строит манифест и кэш кадров 224×224, `train` пишет чекпоинт и историю
в `ml/runs/`, `evaluate` — предсказания и метрики в `ml/results/`. INT8-модель нужна только
для оценки и исследования квантования: в системе работает FP32 (Р-010).

Тесты Python (без GPU; тесты, которым нужен PyTorch, пропускаются, если его нет):

```powershell
.venv\Scripts\python.exe -m pytest
```

## Документация

- [docs/architecture.md](docs/architecture.md) — компоненты и потоки данных;
- [docs/decisions.md](docs/decisions.md) — журнал архитектурных решений;
- [docs/progress.md](docs/progress.md) — ход работ по этапам;
- [docs/experiment-log.md](docs/experiment-log.md) — журнал экспериментов.

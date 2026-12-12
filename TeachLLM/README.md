# TeachLLM: три ролевых агента на структурированных наблюдениях

Подготовка индивидуальных `messages` → проверка данных → отдельный LoRA/QLoRA-адаптер
для MINER, BUILDER и CRAFTER → совместная оценка в MA-CrafText. `CRAFTER` в датасете
означает воина (WARRIOR), а изготовлением предметов занимается BUILDER.
Модель скачивается и работает на вашем GPU; платный LLM API не нужен.

## Что использовать

- `data/build_mappo_sft.py`: исходный MAPPO Parquet → individual/team JSONL.
- `data/split_mappo_roles.py`: individual → miner/builder/crafter с сохранением splits.
- `data/audit_sft.py`: схема, роли, действия, дубли, пересечения эпизодов, неэффективные действия.
- `train/train_sft.py`: обучение одного ролевого адаптера, dry-run, checkpoint/resume.
- `eval/evaluate_actions.py`: совпадение действий на validation/test (это НЕ SR среды).
- `eval/env_service.py`: настоящая среда и CrafText checkers в отдельном JAX-процессе.
- `eval/make_cases.py`: фиксированный список задач/инструкций/seed для rollout.
- `eval/evaluate.py`: три адаптера на одной базовой модели, совместные прохождения.
- `scripts/run.sh`: общая точка запуска; каждая команда поддерживает `--help`.

Старые инструменты MegaPrompt, четыре дублирующих trainer, их evaluation/plotting-скрипты
удалены. Список — `REMOVED_SCRIPTS.txt`; их исходники остаются в git-истории.
Старый пример в `dataset/` сохранён как данные; новый trainer его формат не принимает.

## Установка

Python 3.11. Сначала установите подходящую CUDA-сборку PyTorch 2.6 на сервере,
либо используйте `scripts/install.sh`, затем проверьте `torch.cuda.is_available()`.

```bash
cd /path/to/ma-craftext/TeachLLM
./scripts/install.sh --qlora
# Для обычного LoRA или CPU smoke-test: ./scripts/install.sh
```

Базовая модель: `Qwen/Qwen3-4B-Instruct-2507`. Версии Transformers/PEFT/Accelerate
зафиксированы в `requirements.txt`. Для V100 precision=fp16, для A100/H100 доступен bf16;
режим auto выбирает по устройству. FlashAttention-2 не требуется. На CPU поддержан
LoRA smoke-test, а не практическое обучение 4B. Один запуск обучает одну роль на одном GPU.
Адаптеры можно обучать последовательно на одинаковых исходных весах.

JAX/Craftax оставьте в отдельном рабочем окружении проекта: передавайте его Python через
`--env-python`. Новый код не обновляет и не устанавливает JAX поверх окружения обучения.
Среда по умолчанию использует CPU, модель — CUDA. `TEACHLLM_PYTHON` переопределяет
интерпретатор `scripts/run.sh`.

## Актуальные данные

На проверенной машине находятся:

```bash
DATA_ROOT=/Users/igor/work/HF/datasets
MIX="$DATA_ROOT/heuristic_v4_rl_compatible_20261124/mix_manifest.json"
```

Manifest содержит RL + эвристики **v4**, где строительство, крафт и передачи уже
сохранены. Не путайте его с удалённой маленькой локальной выборкой v3.
`decision_scope=0` не считается ошибкой и не исключается. Центральный учитель может
использовать больше информации, чем локальная модель: это ограничение эксперимента,
а не повод автоматически удалить весь крафт.

Поддерживаются:

- `--data /path/to/mix_manifest.json` с существующей структурой `roles/ROLE/SPLIT/files`;
- `--data /path/to/mappo_roles_snapshot_20261123`;
- несколько `--data`, например RL-каталог и корень эвристического экспорта с `roles/`.

На другом сервере абсолютные пути в manifest нужно обновить, либо передать каталоги
через отдельные `--data`. Не подключайте одновременно manifest и перечисленные в нём
файлы: одинаковый файл дважды запрещён. Номера источников в отчётах соответствуют
порядку `--data` и файлов в manifest; сохраняйте этот порядок между splits и ролями.

```bash
./scripts/run.sh audit --data "$MIX" --output /tmp/sft-audit.json
```

Аудит проходит все роли и splits до выборки обучающих примеров. ID эпизода проверяется
в пространстве своего источника, чтобы независимые выгрузки могли иметь одинаковые ID.
При `audit` проверяется также согласованность splits между ролями. Если исходные seed
есть в metadata, проверяются их пересечения; отдельные sidecar автоматически не
подмешиваются. Отсутствие RL seed не позволяет доказать независимость миров.
Validation эвристик — development; пустой heuristic test не заменяется validation.

Trainer и конвертер исключают некоторые доказуемо неэффективные действия: отсутствие
материалов/апгрейда, недоступную станцию при полностью видимых соседних клетках,
ASCEND на поверхности и пустую передачу воина. Неизвестная клетка не доказывает
отсутствие станции. Отсутствие запроса у партнёра не доказывает неудачу: запрос и GIVE
могут выполняться одновременно. NOOP и перемещения автоматически не удаляются.
Для контрольного эксперимента trainer имеет `--keep-ineffective`.

Это не доказательство оптимальности остальных действий. Исходные JSONL не изменяются.
Системный промпт и observation contract всех источников должны совпадать;
`metadata`, sidecar и финальные состояния не передаются модели.

## Обучение

Сначала dry-run: проверяет все splits, выбирает фиксированную подвыборку и токенизирует
каждый выбранный train/validation пример. Веса модели не загружаются. Ответы не обрезаются:
если пример длиннее контекста, нужно увеличить `--max-length` или явно пересобрать входы.

```bash
./scripts/run.sh train --data "$MIX" --role BUILDER \
  --output runs/builder --max-train 30000 --balance-tasks --dry-run
```

После успешной проверки запустите ту же команду без `--dry-run`:

```bash
./scripts/run.sh train --data "$MIX" --role BUILDER \
  --output runs/builder --max-train 30000 --balance-tasks
./scripts/run.sh train --data "$MIX" --role MINER \
  --output runs/miner --max-train 30000 --balance-tasks
./scripts/run.sh train --data "$MIX" --role CRAFTER \
  --output runs/crafter --max-train 30000 --balance-tasks
```

Начальные параметры: QLoRA NF4, rank=16, alpha=32, dropout=.05, LR=1e-4,
microbatch=1, accumulation=32, один проход, контекст 2048. Это стартовая конфигурация,
не найденный оптимум. `--max-train 0` использует все оставшиеся train-примеры.
`--balance-tasks` равномернее распределяет ограниченную подвыборку по задачам без
дублирования записей; он не задаёт веса источников и не балансирует все действия.
Доли источников/задач выбранной подвыборки записываются в `run_config.json`.
Сравнивайте RL-only с RL+heuristic при одинаковом бюджете; следите за NOOP в v4.

Loss считается только по assistant и завершающим токенам. Проверяется, что токены
inference-prefix совпадают с началом training-последовательности. Паддинг имеет label=-100,
настоящий EOS остаётся обучающим. Packing и неявное усечение отключены.
JSONL индексируются по смещениям на диске: не нужно держать все тексты и токены в RAM.

Артефакты: `run_config.json`, `data_audit.json`, `versions.json`, `checkpoint-N/`, `final/`.
Checkpoint содержит optimizer/scheduler/RNG; `final/` — адаптер и токенизатор для inference.
Не выбирайте лучшую игровую модель только по validation loss.

```bash
./scripts/run.sh train --data "$MIX" --role BUILDER \
  --output runs/builder --max-train 30000 --balance-tasks \
  --resume runs/builder/checkpoint-250
```

Для resume параметры, выбранные файлы (SHA256), chat template и код подготовки должны
совпадать с исходным запуском. Используйте первоначальный output. Для другого эксперимента
создайте новый каталог. Не редактируйте JSONL во время обучения.

## Оценка

```bash
./scripts/run.sh eval-actions --data "$MIX" --role BUILDER \
  --adapter runs/builder/final --split validation --limit 500 \
  --output /tmp/builder-actions.json
```

Неправильный формат ответа отдельно учитывается как ошибка, даже если fallback NOOP
совпал с ответом учителя. Оценка не исправляет ответы поиском названия действия в произвольном тексте.

Для SR сначала создайте воспроизводимый development-набор на реальном каталоге среды:

```bash
ENV_PYTHON=/path/to/craftax-env/bin/python
./scripts/run.sh make-cases --env-python "$ENV_PYTHON" --config easy_train \
  --tasks COLLECT_WOOD PLACE_TABLE MAKE_IRON_PICKAXE MAKE_IRON_SWORD \
  --episodes-per-task 10 --seed-start 10000000 --output /tmp/dev-cases.json
./scripts/run.sh rollout --env-python "$ENV_PYTHON" --config easy_train \
  --miner runs/miner/final --builder runs/builder/final --crafter runs/crafter/final \
  --cases /tmp/dev-cases.json --output runs/dev-rollout --quantize
```

Диапазон seed здесь — пример; его независимость от ваших сборов нужно установить отдельно.
Для финального test резервируйте другие миры и новые инструкции/комбинации задач.
Один и тот же config должен использоваться при создании cases и оценке.

Все три действия выбираются по одному pre-step состоянию и применяются одновременно.
Сериализация наблюдения общая с конвертером; embedding инструкции удаляется по размерности
базовой среды. Для LLM используется текстовая цель; ненужный DistilBERT заменён пустым
embedding-слотом, сами сценарии и checkers остаются оригинальными. История обновляется после каждого шага и обнуляется при reset.
Успех читается из transition info: adapter автоматически сбрасывает состояние эпизода.

В output сохраняются cases, config, steps.jsonl с наблюдениями/ответами, episodes.json,
summary.json: macro/micro SR, SR по задачам, среднее число шагов успешных эпизодов,
ошибки формата/разрешений. Бюджетные остановки помечаются `truncated`.
Логи могут быть большими. Скрипт не выполняет full fine-tuning, обучение коммуникации
или DAgger: эти этапы требуют отдельных экспериментов после SFT-baseline.

## Конвертация новых RL Parquet

```bash
./scripts/run.sh convert --parts /path/to/parts --mode individual --output /tmp/new-sft
./scripts/run.sh split --individual /tmp/new-sft/individual --output /tmp/new-roles
```

Каталоги результата должны быть новыми. Конвертер проверяет полноту и успех эпизодов,
сохраняет историю предложенных действий до фильтрации и поддерживает 8746/8749 наблюдений.
Старый формат 8746 не объявляет REQUEST_SAPLING доступным действием.
Тексты инструкций восстанавливаются из указанного scenario-файла — проверяйте его версию.
Не объединяйте raw-сборы с пересекающимися trajectory_id в одной папке.

CPU Docker-путь `data/run_mappo_sft_hf.py`, `Dockerfile.sft` и `compose.sft.yaml` сохранён
для явной публикации нового dataset в HF. Нужны `HF_TOKEN`, `SFT_OUTPUT_REPO`,
`SFT_SOURCE_REPO`, `SFT_SOURCE_REVISION`, `SFT_SOURCE_FOLDER`. Пропуск битых Parquet по
умолчанию отключён; публикация не является частью обучения и автоматически не запускается.

## Проверки

```bash
python -m unittest discover -s tests -v
TEACHLLM_INTEGRATION=1 python -m unittest discover -s tests -p test_training_integration.py -v
```

Интеграционный тест создаёт маленькую случайную Qwen3 локально: обновление LoRA, сохранение,
resume и загрузка политики проверяются на CPU без скачивания весов. Это проверка
пайплайна, а не качества 4B-модели. CUDA/QLoRA нужно дополнительно проверить коротким
запуском на целевом V100/A100/H100 перед длинным обучением.

## Comet ML: метрики обучения

Comet подключается явно: `--report-to comet_ml`. Ключ передаётся только в
переменной окружения `COMET_API_KEY`; не записывайте его в код и `run_config.json`.
В образе обучения нужен `comet_ml>=3.44,<4`. Задайте также
`COMET_PROJECT_NAME=teach-llm` и `COMET_WORKSPACE=igorrazumvskii`. В Docker
передавайте их через `-e COMET_API_KEY -e COMET_PROJECT_NAME -e COMET_WORKSPACE`.

Trainer отправляет loss, eval_loss, learning rate, gradient norm и другие
числовые метрики. Для отключения автоматической загрузки кода и checkpoints
задайте `COMET_LOG_ASSETS=FALSE` и `COMET_AUTO_LOG_CODE=FALSE`. SR среды не
вычисляется во время SFT и не отправляется автоматически. Для возобновления
существующего experiment задайте `COMET_EXPERIMENT_KEY` и `COMET_MODE=get_or_create`.

`train_by_record_source` и `validation_by_record_source` в `run_config.json`
показывают реальные доли метаданных `new_mappo` и `heuristic_v4` выбранных
примеров. `*_by_source_file` показывает файлы, а `--balance-tasks` не фиксирует
доли источников. Параметр `--report-to` включён в контракт resume: checkpoint,
запущенный с `none`, нельзя продолжить с `comet_ml` без изменения контракта.

Для одного эпизода на каждую задачу конфигурации используйте `make-cases
--all-tasks --episodes-per-task 1`. Добавьте `--gif` к `rollout`, чтобы сохранить
по GIF на эпизод в `gifs/`; `--gif-fps` задаёт скорость (по умолчанию 3).
Каждый кадр содержит три локальных пиксельных вида одного общего состояния,
слева направо MINER, BUILDER, CRAFTER/WARRIOR. Сохраняются начальное состояние
и состояние после каждого действия, включая терминальный кадр до auto-reset.
В `episodes.json` записаны путь и количество отрендеренных кадров.
Для GIF Pillow должен быть установлен в окружении `--env-python`.
Один seed и одна формулировка на задачу — визуальный smoke-test, а не
статистически надёжная оценка SR. За ограничением `--max-steps` следите в поле
`truncated`. Первое обращение к пиксельному рендереру компилирует его на CPU.

## Парная диагностика inference

`eval/compare_inference.py` сравнивает решения адаптера на одних и тех же
записанных состояниях, не выполняя шаги среды и не переобучая модель. Для каждого
состояния запускаются два раздельных сравнения: текущая оценка NF4 без double quant
против NF4 с double quant, и исходная история против пустой истории. Сперва
проверьте `baseline_action_mismatches`: на другой GPU или версии пакетов возможны
расхождения с сохранённым rollout. `baseline_hf_commit_unverified` — переданный
пользователем идентификатор, а не проверка содержимого Hub. Вывод содержит SHA256
файла адаптера и версии библиотек. Изменение решения не является метрикой качества;
проверяйте его на тех же задачах в среде. Пустая история может отличаться от
обучающего распределения. Диагностика занимает GPU и загружает базовую модель
два раза последовательно; запускайте отдельно от rollout на той же GPU.

## Эксперимент: частично скрывать историю на SFT

`--history-dropout 0.5` на train детерминированно выбирает около половины
записей и убирает из них `selected_action_history`, если она непустая. Это не
LoRA dropout: исходные данные, цель, остальные поля и действие-метка не меняются.
Маска постоянна для записи при данном seed/source/trajectory/step/agent, поэтому
resume воспроизводим; она не пересэмплируется на каждой эпохе. Доля фактически
изменённых записей записывается в `train_history_cleared` и может быть ниже 50%,
поскольку начальные истории уже пустые. Validation остаётся без изменений.

По умолчанию `--history-dropout 0` оставляет прежний режим. Этот эксперимент
создаёт новый адаптер с нуля на той же выбранной подвыборке; не используйте его
как resume baseline. Очищение истории может скрыть нужную для задачи информацию;
это гипотеза, не доказанное улучшение. Сравнивайте парные rollout на одинаковых
seed/инструкциях с baseline и проверяйте другие боевые задачи, а не только loss.
Если код обучения изменён, прежний checkpoint не пройдёт строгую проверку хеша
при resume; используйте исходный коммит для старого запуска.

## Последовательный SFT: причинные окна (эксперимент)

`data/build_sequence_sft.py` восстанавливает те же train/validation целевые
шаги, что были выбраны в `--baseline`, проверяет SHA256 исходных файлов и
распределения выбранных шагов. Для каждой цели добавляются до двух строго
соседних предыдущих пар локальных `user observation -> assistant action` той же
роли, задачи, инструкции, источника и эпизода. На пропуске `step_id` контекст
обрывается, будущие данные не добавляются. Train и validation сохраняют исходное
разделение; тестовый файл намеренно пустой, не используйте его как тест.

```bash
python data/build_sequence_sft.py --data /path/to/roles-root \
  --baseline runs/sft-comet/CRAFTER --role CRAFTER --context-turns 2 \
  --output /path/to/new-sequence-dataset
python train/train_sft.py --data /path/to/new-sequence-dataset --role CRAFTER \
  --output runs/sequence-v1/CRAFTER --sequence-context-turns 2 \
  --max-length 4096 --max-train 30000 --max-validation 500 --balance-tasks --dry-run
```

Сравниваемые целевые шаги те же; балансировка и доля эвристик не меняются.
Первые доступные строки после пропусков имеют укороченный контекст. Сводка в
`sequence_report.json` содержит число окон каждой длины и покрытие EAT_COW.
Это не обучает модель планировать и не добавляет данных по выходу из тупика.
В SFT loss маскирует все предыдущие turn, обучается только финальный ответ; если
окно превышает max-length, preflight останавливается без усечения. В test
data не подмешивается и не используется для выбора гиперпараметров.

Для игрового rollout с таким адаптером используйте `--sequence-role CRAFTER
--sequence-turns 2 --sequence-max-length 4096`; остальные две роли продолжают
получать исходные одиночные наблюдения с лимитом `--max-length 2048`. Окно
собирается во время игры из предыдущих наблюдений данной роли и применённых
действий. `steps.jsonl` сохраняет оригинальные `views` и фактические
`model_views`. Прежние адаптеры работают без новых флагов; несоответствие
формата адаптера и параметров оценки вызывает ошибку. Не сочетайте очистку
истории и последовательный контекст для одной роли в одном эксперименте.

Код подготовки данных/тренера изменился: для resume ранее начатого checkpoint
нужно использовать соответствующий старый коммит, иначе проверка SHA откажет.
Выборка мира/формулировки задач всё ещё не доказывает world-level disjointness.

# RKNN conversion (RK3588)

Ubuntu 22.04 x86-64, Python 3.10. Конвертация моделей в `.rknn` без INT8-квантования (batch 1).

## Сборка после клонирования

```bash
sudo apt install -y git git-lfs python3.10 python3.10-venv
git lfs install
git clone https://github.com/hristosina/rk3588_model_preparing.git
cd rk3588_model_preparing
git lfs pull
./setup_rknn.sh
./setup_detr.sh
```

Установщики загружают зафиксированные версии внешних репозиториев и создают отдельные виртуальные окружения. После установки выполните команды из раздела [«Экспорт checkpoint Railways_v3»](#экспорт-checkpoint-railways_v3).

Для исходных `.pt` и `.pth` из `Railways_v3_models/` настроен Git LFS. Перед первым добавлением весов в Git выполните `git lfs install`, затем добавьте `.gitattributes` вместе с весами и проверьте список командой `git lfs ls-files`. [Настройка Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage)

## YOLOv8s

```bash
./yolov8s/pt_to_rknn.sh \
  --weights /path/to/model.pt \
  --imgsz 768 \
  --output /path/to/output/yolov8s_Railways_v3_768.rknn
```

Для исследования входного разрешения предусмотрены тонкие обёртки над тем же
конвертером. Первый необязательный аргумент задаёт веса, второй — каталог вывода:

```bash
./yolov8s/convert_640.sh Railways_v3_models/yolov8s_Railways_v3.pt ./yolov8s/exports
./yolov8s/convert_512.sh Railways_v3_models/yolov8s_Railways_v3.pt ./yolov8s/exports
```

Будут созданы пары `yolov8s_Railways_v3_640.{onnx,rknn}` и
`yolov8s_Railways_v3_512.{onnx,rknn}`. Существующие файлы не перезаписываются;
для сознательной перезаписи при прямом вызове общего конвертера используйте
`--force`. Сборка выполняется для RK3588 в FP-режиме без INT8-квантования.

### YOLOv8s 512×512 с посттренировочным INT8-квантованием

Калибровочная выборка формируется только из обучающей части Railways_v3. Число
300 является начальной конфигурацией и может быть изменено аргументом `--count`:

```bash
python3 tools/build_calibration_set.py \
  --images /path/to/Railways_v3.yolov8/train/images \
  --labels /path/to/Railways_v3.yolov8/train/labels \
  --output calibration/yolov8s_512_seed20261214 \
  --count 300 --seed 20261214

./yolov8s/pt_to_rknn_int8_512.sh \
  Railways_v3_models/yolov8s_Railways_v3.pt \
  calibration/yolov8s_512_seed20261214/dataset.txt \
  yolov8s/exports/yolov8s_Railways_v3_512_int8.rknn
```

Если веса и подготовленная калибровочная выборка находятся в стандартных путях,
весь этап портирования запускается одной командой из корня репозитория:

```bash
./yolov8s/build_int8_512.sh
```

Обёртка вызывает общий `pt_to_rknn.sh`; экспорт ONNX остаётся тем же, меняется
только этап RKNN build. Зафиксированы `asymmetric_quantized-8`, алгоритм
`normal`, метод `channel`, `mean=[0,0,0]`, `std=[255,255,255]` и
`quant_img_RGB2BGR=False`. В dataset.txt перечисляются исходные uint8 JPG/PNG:
заранее делить пиксели на 255 нельзя. Журнал, ONNX, RKNN и JSON с параметрами и
контрольными суммами сохраняются рядом, существующая FP-модель не заменяется.

## YOLO12s

Выберите реализацию, на которой обучена модель:

```bash
# Стандартная Ultralytics (AAttn.qkv)
./yolov12s/pt_to_rknn.sh /path/to/model.pt standard

# Оригинальный YOLOv12-Turbo (AAttn.qk и AAttn.v)
./yolov12s/pt_to_rknn.sh /path/to/model.pt turbo
```

Оба варианта используют `yolov12s/.venv`. Результаты сохраняются как `model.onnx` и `model.rknn` в каталоге соответствующей модели. При одинаковом исходном имени повторный запуск перезапишет результаты.

Оба общих скрипта YOLO поддерживают квадратный вход, кратный 32. Для YOLOv8s
предпочтителен явный интерфейс `--weights`, `--imgsz`, `--output`; старый
позиционный вызов сохранён для совместимости.

`pt_to_rknn.sh` не проверяет количество классов; для запуска на RK3588 нужна постобработка, соответствующая выходам конкретного ONNX/RKNN.

## RT-DETR-R18, RT-DETRv2-S и RF-DETR-Nano

На Ubuntu 22.04 x86-64 с Python 3.10 выполните из корня проекта:

```bash
./setup_detr.sh
# Для установки только одной модели укажите её каталог.
./setup_detr.sh rtdetrv2_s
```

Скрипт создаёт отдельное окружение `.venv` для каждой выбранной модели. Для обоих RT-DETR он получает зафиксированную ревизию официальной реализации PyTorch. Для конвертации используется RKNN-Toolkit2 2.5.0. Установка загружает исходники и зависимости. При экспорте используются переданные локальные веса.

```bash
./rtdetr_r18/pt_to_rknn.sh /path/to/checkpoint.pth --config /path/to/r18_training.yml
./rtdetrv2_s/pt_to_rknn.sh /path/to/checkpoint.pth --config /path/to/v2_s_training.yml
./rfdetr_nano/pt_to_rknn.sh /path/to/checkpoint_best_total.pth
```

Принимаются доверенные checkpoint `.pth` и `.pt` из соответствующей официальной реализации PyTorch. Для RT-DETR передайте YAML, использованный при обучении, с сохранёнными относительными путями `__include__` и числом классов. Без `--config` используются штатные конфигурации COCO. Экспорт RT-DETR берёт веса из `ema.module`, если они есть, или из `model`. Экспортёр RF-DETR-Nano использует Roboflow RF-DETR 1.3.0 и ожидает совместимый checkpoint с ключом `model`. Число классов определяется по размеру головы. Размер берётся из метаданных Nano, если они сохранены, или из штатной конфигурации (384×384).

В каталоге выбранной модели создаются ONNX, RKNN и журнал `.build.log` с суффиксом `_no_gridsample` для RT-DETR-R18 и RF-DETR-Nano и `_no_gridsample_masked` для RT-DETRv2-S. Экспортёр воспроизводит используемый детекторами режим `GridSample` через билинейную выборку четырёх соседей с нулевым заполнением. В RT-DETRv2-S вклад соседей за границами обнуляется масками. Такой граф убирает пару `Pad → Transpose`, на которой завершался предыдущий прогон. Повторный запуск заменяет соответствующие файлы. Чтобы сохранить ONNX и запускать сборку RKNN отдельно, используйте:

```bash
./rtdetrv2_s/pt_to_rknn.sh /path/to/checkpoint.pth --config /path/to/v2_s_training.yml --onnx-only
./rtdetrv2_s/pt_to_rknn.sh ./rtdetrv2_s/checkpoint_no_gridsample_masked.onnx --from-onnx
```

Все три экспортёра используют ONNX opset 17 и один статический вход `float32 [1, 3, H, W]` в порядке RGB. Для стандартных конфигураций RT-DETR вход имеет размер 640×640. Для RKNN задана платформа `rk3588` и сборка с `do_quantization=False`. Масштабирование входа и постобработка выполняются при будущем запуске отдельно от графа.

| Модель | Подготовка входа для стандартной конфигурации | Выходы ONNX |
| --- | --- | --- |
| RT-DETR-R18 и RT-DETRv2-S | RGB, значения в диапазоне [0, 1] | `pred_boxes`, `pred_logits` |
| RF-DETR-Nano | RGB, значения в диапазоне [0, 1] с нормализацией ImageNet | `dets` (координаты), `labels` (логиты) |

Координаты представлены нормализованными `cx, cy, w, h`. Подготовку входа следует сверить с конфигурацией обучения. Экспорт ONNX и сборка RKNN проверены на обученных весах Railways_v3. Выполнение графов на плате предстоит проверить.

## Экспорт checkpoint Railways_v3

После настройки окружений выполните из корня проекта:

```bash
./yolov8s/pt_to_rknn.sh Railways_v3_models/yolov8s_Railways_v3.pt 768
# YOLOv12s собирайте с контрольным кадром по инструкции ниже.
./rtdetr_r18/pt_to_rknn.sh Railways_v3_models/rtdetr_r18_Railways_v3.pth --config rtdetr_r18/railways_v3.yml
./rtdetrv2_s/pt_to_rknn.sh Railways_v3_models/rtdetrv2_s_Railways_v3.pth --config rtdetrv2_s/railways_v3.yml
./rfdetr_nano/pt_to_rknn.sh Railways_v3_models/rfdetr_nano_Railways_v3.pth
```

Эти команды используют вход 768×768, соответствующий размеру обучения всех пяти моделей Railways_v3. ONNX и RKNN сохраняются в каталогах отдельных моделей.

## Повторная проверка на RK3588

Для диагностики YOLOv12s сохраните проблемный кадр после того же letterbox в RGB `uint8 [768,768,3]` как `frame.npy`. Сборка `--verify` использует стандартные правила слияния, а `--no-sdpa` отключает два правила SDPA. Обе сравнивают сырые выходы ONNX Runtime и RKNN Simulator перед экспортом. Передайте максимальную абсолютную ошибку координат в пикселях (`BOX_ATOL`) и вероятностей (`SCORE_ATOL`) по вашему протоколу. Результаты записываются с суффиксами `_verified` и `_no_sdpa_verified`. Если допуск превышен, скрипт завершается ошибкой и сохраняет `.verify.log`.

```bash
./yolov12s/pt_to_rknn.sh Railways_v3_models/yolov12s_Railways_v3.pt standard 768 \
    --verify frame.npy "$BOX_ATOL" "$SCORE_ATOL"
```

Для повторной проверки RT-DETRv2-S используйте `rtdetrv2_s_Railways_v3_no_gridsample_masked.rknn`. Зафиксируйте фактически загруженную версию `librknnrt.so`, версию драйвера RKNPU из журнала ядра и полный вывод Runtime. Toolkit2 2.5.0 собирает модель без INT8. Работу этой версии графа нужно проверить на RK3588.

Проверьте один и тот же подготовленный файл `frame.npy` сначала с ONNX на ПК, затем с RKNNLite 2.5.0 на плате. Скрипт сам выполняет нужную нормализацию и сохраняет выходы до постобработки.

```bash
# Ubuntu
./yolov12s/.venv/bin/python check_port.py onnx yolov12s \
    yolov12s/yolov12s_Railways_v3_verified.onnx frame.npy yolo-ort.npz

# RK3588, куда скопированы скрипт, RKNN, frame.npy и yolo-ort.npz
timeout 120s python3 check_port.py rknn yolov12s \
    yolov12s_Railways_v3_verified.rknn frame.npy yolo-rknn.npz --reference yolo-ort.npz
```

Запускайте обычный и изменённый YOLOv12s отдельно на том же кадре. Для DETR используйте те же команды с именем модели `rtdetr_r18`, `rtdetrv2_s` или `rfdetr_nano`, соответствующим артефактом и RGB-входом, подготовленным для этой модели. Запускайте каждый RKNN в своём процессе. Скрипт проверяет формы, конечность значений и диапазон вероятностей YOLOv12s. При передаче эталона он выводит абсолютную ошибку и косинусное сходство. Прохождение этих проверок подтверждает запуск на данном кадре. Сопоставление детекций и оценка качества требуют отдельной выборки.

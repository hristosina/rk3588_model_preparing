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
./yolov8s/pt_to_rknn.sh /path/to/model.pt
```

## YOLO12s

Выберите реализацию, на которой обучена модель:

```bash
# Стандартная Ultralytics (AAttn.qkv)
./yolov12s/pt_to_rknn.sh /path/to/model.pt standard

# Оригинальный YOLOv12-Turbo (AAttn.qk и AAttn.v)
./yolov12s/pt_to_rknn.sh /path/to/model.pt turbo
```

Оба варианта используют `yolov12s/.venv`. Результаты сохраняются как `model.onnx` и `model.rknn` в каталоге соответствующей модели. При одинаковом исходном имени повторный запуск перезапишет результаты.

Оба скрипта YOLO принимают необязательный последний аргумент `imgsz` для квадратного входа. Укажите положительное целое, кратное 32. По умолчанию используется 512.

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

По умолчанию в каталоге выбранной модели создаются `<имя>.onnx` и `<имя>.rknn`. Повторный запуск с тем же именем заменяет соответствующие файлы. Чтобы сохранить ONNX и запускать сборку RKNN отдельно, используйте:

```bash
./rtdetrv2_s/pt_to_rknn.sh /path/to/checkpoint.pth --config /path/to/v2_s_training.yml --onnx-only
./rtdetrv2_s/pt_to_rknn.sh ./rtdetrv2_s/checkpoint.onnx --from-onnx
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
./yolov12s/pt_to_rknn.sh Railways_v3_models/yolov12s_Railways_v3.pt standard 768
./rtdetr_r18/pt_to_rknn.sh Railways_v3_models/rtdetr_r18_Railways_v3.pth --config rtdetr_r18/railways_v3.yml
./rtdetrv2_s/pt_to_rknn.sh Railways_v3_models/rtdetrv2_s_Railways_v3.pth --config rtdetrv2_s/railways_v3.yml
./rfdetr_nano/pt_to_rknn.sh Railways_v3_models/rfdetr_nano_Railways_v3.pth
```

Эти команды используют вход 768×768, соответствующий размеру обучения всех пяти моделей Railways_v3. ONNX и RKNN сохраняются в каталогах отдельных моделей.

# Экспериментальный Light Lab

Стенд воспроизводит финальный двухконтурный рендер fish001/z002 на сохранённой сцене с выращенными масками. Регуляторы меняют центр, переход к ободку, эмпирические дуги, яркие группы, ореол и зерно. Формулы и происхождение параметров описаны в [модели свечения](../../docs/модель_свечения_light_lab.md).

## Входные артефакты

Скопируйте следующие входные файлы из рабочей копии эксперимента. Пути указаны относительно корня BebraFish:

- `outputs/figure5lm_core_fit/dexter/no-added-background/` целиком. В каталоге лежат `manifest.json`, `scene.npz`, `profile.npz`, `reference.tiff` и `real-masks.npz`. Исходник на Dexter находится в `kisor@dexter:/raid/kisor/projects/BebraFish/calibration-pilot/outputs/light-lab-no-added-background/`.
- `outputs/figure5lm_core_fit/dexter/empirical-width/inward/brightness/locked-width-assignments.npz`. Назначения внутренних переходов для сохранённых синтетических центров.
- `outputs/figure5lm_pilot/windows.json` и `outputs/figure5lm_pilot/author/instances.npz`. Калибровочные и контрольные окна, а также псевдомаски авторов из архива Figure 5l,m.
- `outputs/figure5lm_author_centers/empirical-soma/donor-bank.npz`. Кривые яркости ободка, извлечённые из того же z002.

На чистом клоне нужны эти входы. Сцены и производные массивы не поставляются с исходным кодом. Параметры `--artifacts`, `--pilot` и `--donors` позволяют указать другое расположение. Стенд проверяет seed и совпадение центров с назначениями ширины.

## Запуск

Из корня репозитория с установленными зависимостями из `requirements-analysis.txt`:

```sh
PYTHONPATH=.:simcalc_zebrafish_pipeline .venv/bin/python experiments/soma-light/lab.py --port 8879
```

Откройте [стенд](http://127.0.0.1:8879/core-light). Исходная колонка рассчитывается при запуске из `scene-config.json`. В браузере можно скачать полный TIFF или JSON текущих настроек.

Последний использованный пресет сохранён в [example-preset.json](example-preset.json). Его можно передать неизменённым в API экспорта:

```sh
curl -fsS -H 'Content-Type: application/json' \
  --data-binary @experiments/soma-light/example-preset.json \
  http://127.0.0.1:8879/core-light/tiff -o outputs/experimental-scene.tiff
```

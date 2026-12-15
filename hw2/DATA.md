# Данные для домашнего задания 2

Маслак Иван Александрович

[Архив Дзена на Dropbox](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1) из [условия задания](https://docs.google.com/document/d/1_gL7obhUxAD09bunubvA9k6y0zs4KZ-N4aznk_OrVWw/edit?tab=t.0). Для архива и извлечённых файлов потребуется около 1,53 ГБ.

## Подготовка данных

Выполните команды из каталога `hw2` в macOS или Linux. Контрольная сумма соответствует копии архива, использованной для этой работы.

```bash
mkdir -p data/zen_dataset
curl -fL --retry 4 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' -o data/zen_dataset.tar.gz
echo 'fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3  data/zen_dataset.tar.gz' | shasum -a 256 -c - &&
  tar -xzf data/zen_dataset.tar.gz -C data \
    zen_dataset/user_ratings.gz zen_dataset/item_meta.gz zen_dataset/item_counts.csv
gzip -t data/zen_dataset/user_ratings.gz data/zen_dataset/item_meta.gz
```

## Файлы в `data/zen_dataset/`

- `user_ratings.gz` — словари оценок пользователей. Для построения истории, обучения и валидации используем `trainRatings`. Словарь `testRatings` оставляем для итогового подсчёта метрик.
- `item_meta.gz` — метаданные публикаций.
- `item_counts.csv` — дополнительные счётчики из архива.

Файлы с расширением `.gz` оставьте сжатыми. Каталог `data/` исключён из Git.

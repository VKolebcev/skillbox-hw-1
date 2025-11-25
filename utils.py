import matplotlib.pyplot
import numpy
import pandas


def plot_distribution(df, column, top_n=15, figsize=(10, 6)):
    """
    Горизонтальный bar график распределения категорий (TOP-N) для одного столбца.
    Используется как до нормализации, так и после — вы просто передаете df.
    """

    vc = df[column].value_counts(normalize=True) * 100
    vc = vc.head(top_n)

    matplotlib.pyplot.figure(figsize=figsize)
    matplotlib.pyplot.barh(vc.index, vc.values)
    matplotlib.pyplot.xlabel("Доля, %")
    matplotlib.pyplot.title(f"Распределение {column} (TOP-{top_n})")
    matplotlib.pyplot.gca().invert_yaxis()
    matplotlib.pyplot.show()


def plot_all_distributions(df, top_os=10, top_browser=15, top_brand=20):
    """
    Строит графики для device_os, device_browser, device_category, device_brand.
    Один вызов = сразу 4 графика.
    """

    # 1. device_os
    plot_distribution(df, "device_os", top_n=top_os, figsize=(8, 5))

    # 2. device_browser
    plot_distribution(df, "device_browser", top_n=top_browser, figsize=(12, 6))

    # 3. device_category
    plot_distribution(df, "device_category", top_n=10, figsize=(8, 5))

    # 4. device_brand
    plot_distribution(df, "device_brand", top_n=top_brand, figsize=(14, 7))


def plot_heatmap(df, rows, cols, top_rows=15, top_cols=10, figsize=(14, 8), title=""):
    """
    df — DataFrame
    rows — колонка для строк heatmap
    cols — колонка для столбцов heatmap
    top_rows — топ N брендов по строкам
    top_cols — топ N категорий по столбцам
    """

    # Группировка
    pivot = df.groupby([rows, cols], observed=True).size().unstack(fill_value=0)

    # Отбираем топ по строкам
    top_r = pivot.sum(axis=1).sort_values(ascending=False).head(top_rows).index
    pivot = pivot.loc[top_r]

    # Отбираем топ по столбцам
    top_c = pivot.sum(axis=0).sort_values(ascending=False).head(top_cols).index
    pivot = pivot[top_c]

    # Переводим в проценты для читаемости
    pivot_percent = pivot.div(pivot.sum(axis=1), axis=0) * 100

    matplotlib.pyplot.figure(figsize=figsize)
    matplotlib.pyplot.imshow(pivot_percent, cmap="Blues", aspect="auto")

    matplotlib.pyplot.colorbar(label="Доля, %")

    matplotlib.pyplot.xticks(
        ticks=numpy.arange(len(pivot_percent.columns)), labels=pivot_percent.columns, rotation=45, ha="right"
    )
    matplotlib.pyplot.yticks(ticks=numpy.arange(len(pivot_percent.index)), labels=pivot_percent.index)

    matplotlib.pyplot.title(title)
    matplotlib.pyplot.tight_layout()
    matplotlib.pyplot.show()


def get_na_info(df):
    print(f"Размерность таблицы: {df.shape}")
    print(f"Количество полностью заполненных объектов из всей выборки: {df.dropna().shape[0]}")
    print(
        f"Процент полностью заполненных объектов из всей выборки: {df.dropna().shape[0] / df.shape[0] * 100:.2f}%"
    )

    print(f"{'Колонка':<20}{'Количство пропущенных':<25}{'Процент':>3}")
    for column, count in df.isna().sum().sort_values(ascending=False).items():
        if count:
            print(f"{column:<20}{count:<25}{count / df.shape[0] * 100:>3.2f}%")


def compress_categories(series: pandas.Series, min_fraction: float, prefix: str = "other_") -> pandas.Series:
    """
    Оставляет значения с долей >= min_fraction,
    все остальные заменяет на prefix + имя колонки.
    """
    value_share = series.value_counts(normalize=True)
    major_values = value_share[value_share >= min_fraction].index
    return series.where(series.isin(major_values), prefix + series.name)

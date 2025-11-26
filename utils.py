import matplotlib.pyplot
import numpy
import pandas
import matplotlib.ticker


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


def plot_conversion_by_category(df, col, top_n=None, figsize=(12, 5), min_sessions=100):
    stats = (
        df.groupby(col, observed=True)
        .agg(sessions=("target", "count"), conversions=("target", "sum"), conv_rate=("target", "mean"))
        .reset_index()
    )
    stats["conv_rate_pct"] = stats["conv_rate"] * 100

    # Фильтруем редкие категории
    stats = stats[stats["sessions"] >= min_sessions]

    # Сортируем по конверсии
    stats = stats.sort_values("conv_rate_pct", ascending=True)

    def thousands_formatter(x, pos):
        if x >= 1_000_000:
            return f"{x/1_000_000:.1f}M"
        elif x >= 1_000:
            return f"{x/1_000:.0f}K"
        return f"{x:.0f}"

    formatter = matplotlib.ticker.FuncFormatter(thousands_formatter)

    # Берём топ-N если указано
    if top_n:
        stats = stats.tail(top_n)

    figure, (axis1, axis2) = matplotlib.pyplot.subplots(1, 2, figsize=figsize)

    # Левый график: количество сессий
    axis1.barh(stats[col].astype(str), stats["sessions"], color="#2EC4B6")
    axis1.set_xlabel("Количество сессий")
    axis1.set_title(f"{col}: объём трафика")
    axis1.xaxis.set_major_formatter(formatter)

    # Правый график: конверсия
    bars = axis2.barh(stats[col].astype(str), stats["conv_rate_pct"], color="#1D3557")
    axis2.set_xlabel("Конверсия, %")
    axis2.set_title(f"{col}: конверсия")

    # Добавляем подписи конверсии
    for bar, pct in zip(bars, stats["conv_rate_pct"]):
        axis2.text(
            bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2, f"{pct:.2f}%", va="center", fontsize=9
        )

    # Базовая конверсия — вертикальная линия
    base_conv = df["target"].mean() * 100
    axis2.axvline(base_conv, color="red", linestyle="--", linewidth=1, label=f"Baseline: {base_conv:.2f}%")
    axis2.legend(loc="lower right")

    matplotlib.pyplot.tight_layout()
    matplotlib.pyplot.show()

    return stats


def plot_conversion_heatmap(df, col1, col2, figsize=(10, 6), min_sessions=100):

    pivot_conv = df.pivot_table(values="target", index=col1, columns=col2, aggfunc="mean") * 100

    # Считаем количество сессий для фильтрации
    pivot_count = df.pivot_table(values="target", index=col1, columns=col2, aggfunc="count")

    # Маскируем ячейки с малым количеством сессий
    pivot_conv = pivot_conv.where(pivot_count >= min_sessions)

    figure, axis = matplotlib.pyplot.subplots(figsize=figsize)

    # Heatmap
    im = axis.imshow(pivot_conv.values, cmap="RdYlGn", aspect="auto")

    # Подписи осей
    axis.set_xticks(range(len(pivot_conv.columns)))
    axis.set_xticklabels(pivot_conv.columns.astype(str), rotation=45, ha="right")
    axis.set_yticks(range(len(pivot_conv.index)))
    axis.set_yticklabels(pivot_conv.index.astype(str))

    axis.set_xlabel(col2)
    axis.set_ylabel(col1)
    axis.set_title(f"Конверсия (%): {col1} × {col2}")

    # Colorbar
    cbar = figure.colorbar(im, ax=axis)
    cbar.set_label("Конверсия, %")

    # Подписи значений в ячейках
    for i in range(len(pivot_conv.index)):
        for j in range(len(pivot_conv.columns)):
            val = pivot_conv.iloc[i, j]
            if pandas.notna(val):
                color = (
                    "white"
                    if val < pivot_conv.min().min() + (pivot_conv.max().max() - pivot_conv.min().min()) / 2
                    else "black"
                )
                axis.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

    matplotlib.pyplot.tight_layout()
    matplotlib.pyplot.show()

    return pivot_conv

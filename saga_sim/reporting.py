import csv
import json
import os
from pathlib import Path

from .config import NAMES
from .experiments import flatten


def export_csv(output, manifest, summary):
    output = Path(output)
    rows = []
    for scenario in summary:
        cfg = scenario["config"]
        for key, metric in scenario["metrics"].items():
            if "mean" not in metric:
                continue
            rows.append({"scenario_id": scenario["id"], "groups": ",".join(scenario["groups"]),
                         "arrival_rate": cfg["arrival_rate"], "payment_failure": cfg["failure_probs"][2],
                         "retries": cfg["retries"], "metric": key, **metric})
    write_csv(output / "summary.csv", rows)
    rows = []
    for scenario in manifest["scenarios"]:
        for replica in range(manifest["replicas"]):
            path = output / "replicas" / f"{scenario['id']}_r{replica:03}.json"
            record = json.loads(path.read_text())
            rows.append({"scenario_id": scenario["id"], "replica": replica, "seed": record["seed"],
                         "wall_seconds": record["wall_seconds"], **flatten(record["result"])})
    write_csv(output / "replicas.csv", rows)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def value(scenario, key):
    return scenario["metrics"][key]["mean"]


def plots(output, summary):
    output = Path(output)
    # Avoid writing matplotlib's cache to the user's home directory.
    os.environ.setdefault("MPLCONFIGDIR", str(output.resolve() / ".mpl-cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(output.resolve() / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    def series(ax, items, x, key, label, scale=1):
        metrics = [item["metrics"][key] for item in items]
        means = np.array([m["mean"] for m in metrics]) * scale
        errors = np.array([max(0, m["mean"] - m["ci95_low"]) if m["ci95_low"] is not None else 0
                           for m in metrics]) * scale
        lower_error = np.minimum(errors, means)
        upper_error = (np.minimum(errors, scale - means)
                       if key.startswith("proportions.") or key.endswith(".utilization") else errors)
        ax.errorbar(x, means, yerr=np.array([lower_error, upper_error]), marker="o", capsize=3,
                    label=label, linewidth=1.6)
        ax.grid(alpha=.22)

    def save(fig, name, caption):
        fig.suptitle(caption, fontsize=12)
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=170, bbox_inches="tight")
        fig.savefig(figures / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    load = sorted([s for s in summary if "load" in s["groups"]],
                  key=lambda s: s["config"]["arrival_rate"])
    if load:
        x = [s["config"]["arrival_rate"] for s in load]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        series(axes[0], load, x, "lifetime.mean_s", "Среднее", 1000)
        series(axes[0], load, x, "lifetime.p95_s", "95-й перцентиль", 1000)
        axes[0].axhline(500, color="gray", linestyle="--", label="Ориентир SLA 500 мс")
        axes[0].set(xlabel="Поток заказов, 1/с", ylabel="Время саги, мс")
        axes[0].legend()
        for name in NAMES:
            series(axes[1], load, x, f"services.{name}.utilization", name)
        axes[1].set(xlabel="Поток заказов, 1/с", ylabel="Доля занятости каналов", ylim=(0, 1))
        axes[1].legend()
        save(fig, "load", "Влияние нагрузки; интервалы 95 % по независимым репликам")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        for name in NAMES:
            series(axes[0], load, x, f"services.{name}.mean_wait_s", name, 1000)
            series(axes[1], load, x, f"services.{name}.mean_queue", name)
        axes[0].set(xlabel="Поток заказов, 1/с", ylabel="Ожидание канала, мс")
        axes[1].set(xlabel="Поток заказов, 1/с", ylabel="Средняя длина очереди")
        axes[0].legend()
        axes[1].legend()
        save(fig, "queues", "Очереди сервисов; интервалы 95 % по репликам")

    payment = sorted([s for s in summary if "payment" in s["groups"]],
                     key=lambda s: s["config"]["failure_probs"][2])
    if payment:
        x = [100 * s["config"]["failure_probs"][2] for s in payment]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        for key, label in (("COMPLETED", "Успех"), ("COMPENSATED", "Компенсировано")):
            series(axes[0], payment, x, f"proportions.{key}", label, 100)
        series(axes[1], payment, x, "recovery.mean_s", "Время восстановления", 1000)
        series(axes[1], payment, x, "inconsistency.mean_s", "Полное окно", 1000)
        axes[0].set(xlabel="Вероятность отказа Payment, %", ylabel="Доля саг, %")
        axes[1].set(xlabel="Вероятность отказа Payment, %", ylabel="Время, мс")
        for ax in axes:
            ax.legend()
        save(fig, "payment", "Влияние отказов оплаты; определения времён различаются")

    retries = sorted([s for s in summary if "retries" in s["groups"]],
                     key=lambda s: s["config"]["retries"])
    if retries:
        x = [s["config"]["retries"] for s in retries]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        series(axes[0], retries, x, "proportions.FAILED", "Модель", 100)
        axes[0].plot(x, [s["analytic"]["FAILED"] * 100 for s in retries], "--", label="Аналитика")
        axes[0].set_yscale("symlog", linthresh=.00001)
        axes[0].set(xlabel="Максимум повторов компенсации", ylabel="FAILED, % (symlog)")
        series(axes[1], retries, x, "mean_compensation_retries", "Повторы компенсаций")
        axes[1].set(xlabel="Максимум повторов компенсации", ylabel="Дополнительные вызовы / сага")
        for ax in axes:
            ax.legend()
        save(fig, "retries", "Повторы компенсаций; ноль наблюдений не доказывает нулевой риск")

    interaction = [s for s in summary if "interaction" in s["groups"]]
    if interaction:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        for rate in (20, 60):
            for probability in (.05, .20):
                items = sorted([s for s in interaction if s["config"]["arrival_rate"] == rate
                                and s["config"]["failure_probs"][2] == probability],
                               key=lambda s: s["config"]["retries"])
                if not items:
                    continue
                x = [s["config"]["retries"] for s in items]
                label = f"λ={rate}, p3={probability:.0%}"
                series(axes[0], items, x, "proportions.FAILED", label, 100)
                series(axes[1], items, x, "lifetime.p95_s", label, 1000)
        axes[0].set_yscale("symlog", linthresh=.00001)
        axes[0].set(xlabel="Максимум повторов компенсации", ylabel="FAILED, % (symlog)")
        axes[1].set(xlabel="Максимум повторов компенсации", ylabel="T95, мс")
        for ax in axes:
            ax.legend(fontsize=8)
        save(fig, "interaction", "Совместное влияние нагрузки, отказов и повторов")


def report(output, manifest, summary):
    output = Path(output)
    base = manifest["scenarios"][0]["config"]
    lines = ["# Результаты имитационного исследования Saga", "",
             f"Выполнено {len(summary)} уникальных сценариев, по {manifest['replicas']} независимых "
             "реплик на сценарий. Все значения ниже вычислены программой из сохранённых прогонов.", "",
             "## Условия и достоверность", "",
             f"Горизонт {base['horizon']:g} с, первые {base['warmup']:g} с — разгон. Доли исходов рассчитаны для заказов, "
             "поступивших после разгона; ACTIVE означает незавершённость на горизонте. Время саги "
             f"оценивается по завершившимся сагам. Ресурсные метрики интегрируются в окне [{base['warmup']:g}, {base['horizon']:g}). "
             "Графики и summary.csv содержат 95-процентные интервалы Стьюдента между репликами. "
             "На графиках интервалы ограничены физически допустимой областью; в CSV сохранены исходные "
             "интервалы Стьюдента. Это оценка случайного разброса модели, а не подтверждение её "
             "соответствия реальному магазину.", "",
             "Время восстановления отсчитывается от обнаружения отказа до завершения компенсаций. "
             "Полное окно несогласованности — от первого бизнес-эффекта до полной компенсации. "
             "Отказ создания заказа даёт нулевое окно. Для FAILED конечное время восстановления не определено.", "",
             "## Сопоставление с пилотной таблицей", "",
             "Исходные ориентиры взяты из таблицы 4 одобренного Word-документа. Сопоставление не "
             "является настройкой программы на заданный ответ. Seeds и исходный код пилота не предоставлены, "
             "поэтому точное воспроизведение его чисел не заявляется.", "",
             "| Сценарий | Успех, % | FAILED, % | Среднее, мс | T95, мс | Payment ρ | Payment ожидание, мс |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    pilots = [s for s in summary if "pilot" in s["groups"]]
    for scenario in pilots:
        cfg = scenario["config"]
        label = f"λ={cfg['arrival_rate']:g}; p3={cfg['failure_probs'][2]:.0%}"
        lines.append(f"| {label} | {100 * value(scenario, 'proportions.COMPLETED'):.3f} | "
                     f"{100 * value(scenario, 'proportions.FAILED'):.5f} | "
                     f"{1000 * value(scenario, 'lifetime.mean_s'):.1f} | "
                     f"{1000 * value(scenario, 'lifetime.p95_s'):.1f} | "
                     f"{value(scenario, 'services.Payment.utilization'):.3f} | "
                     f"{1000 * value(scenario, 'services.Payment.mean_wait_s'):.2f} |")
    pilot_reference = {(20, .05): (230, 380, .29, 0), (20, .15): (231, 390, .29, 0),
                       (50, .05): (242, 402, .72, 10.8), (60, .05): (274, 471, .86, 42.6)}
    lines += ["", "Разности «новая модель минус исходный пилот»:", "",
              "| λ; p3 | Среднее, мс | T95, мс | Payment ρ | Payment ожидание, мс |",
              "|---|---:|---:|---:|---:|"]
    for s in pilots:
        cfg = s["config"]
        key = (cfg["arrival_rate"], cfg["failure_probs"][2])
        ref = pilot_reference[key]
        measured = [value(s, "lifetime.mean_s") * 1000, value(s, "lifetime.p95_s") * 1000,
                    value(s, "services.Payment.utilization"), value(s, "services.Payment.mean_wait_s") * 1000]
        diffs = [a - b for a, b in zip(measured, ref)]
        lines.append(f"| {key[0]:g}; {key[1]:.0%} | {diffs[0]:+.1f} | {diffs[1]:+.1f} | "
                     f"{diffs[2]:+.3f} | {diffs[3]:+.2f} |")
    lines += ["", "В новой реализации на каждый вызов приходятся доставка команды и ответа, "
              "а таймаут ограничивает обслуживание после получения канала. Отличия времён могут зависеть "
              "от этих правил и от того, какие исходы включались в среднее исходного пилота. "
              "Причину каждого расхождения нельзя установить без его кода. Доли исходов дополнительно "
              "проверяются по аналитическим вероятностям.", "",
              "## Все сценарии и редкие отказы", "",
              "| λ | p3, % | Повторы | Заказов | FAILED, шт. | FAILED, % | Аналитика FAILED, % | ACTIVE, % | T95, мс |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ordered = sorted(summary, key=lambda s: (s["config"]["arrival_rate"],
                                           s["config"]["failure_probs"][2], s["config"]["retries"]))
    for s in ordered:
        cfg, rare = s["config"], s["metrics"]["rare_failure_diagnostic"]
        lines.append(f"| {cfg['arrival_rate']:g} | {100 * cfg['failure_probs'][2]:g} | {cfg['retries']} | "
                     f"{rare['total_orders']} | {rare['total_failures']} | "
                     f"{100 * value(s, 'proportions.FAILED'):.6f} | {100 * s['analytic']['FAILED']:.6f} | "
                     f"{100 * value(s, 'proportions.ACTIVE'):.5f} | {1000 * value(s, 'lifetime.p95_s'):.1f} |")
    lines += ["", "При числе FAILED менее 20 оценка его относительной частоты остаётся грубой. "
              "Порог 20 событий — диагностический ориентир, не гарантия заданной точности. "
              "Для нуля событий summary.json содержит одностороннюю биномиальную верхнюю границу "
              "95 % при допущении независимости исходов; активные саги остаются цензурированными. "
              "Нулевой интервал Стьюдента при нулях во всех репликах не доказывает нулевой риск.", ""]

    load = sorted([s for s in summary if "load" in s["groups"]], key=lambda s: s["config"]["arrival_rate"])
    if load:
        low, high = load[0], load[-1]
        bottleneck = max(NAMES, key=lambda name: value(high, f"services.{name}.utilization"))
        sla_pass = [s["config"]["arrival_rate"] for s in load
                    if value(s, "lifetime.p95_s") <= .5]
        lines += ["## Выводы по выполненным прогонам", "",
                  f"При максимальной исследованной нагрузке наиболее загружен {bottleneck}: "
                  f"ρ={value(high, f'services.{bottleneck}.utilization'):.3f}. "
                  f"При увеличении потока с {low['config']['arrival_rate']:g} до "
                  f"{high['config']['arrival_rate']:g} заказов/с оценка T95 меняется с "
                  f"{1000 * value(low, 'lifetime.p95_s'):.1f} до {1000 * value(high, 'lifetime.p95_s'):.1f} мс.", "",
                  f"На проверенной сетке точечная оценка T95 не выше 500 мс при λ: "
                  f"{', '.join(f'{v:g}' for v in sla_pass) if sla_pass else 'ни одном значении'}. "
                  "Это не определение точной предельной интенсивности: для неё нужна более мелкая сетка "
                  "возле пересечения и учёт доверительного интервала.", ""]
    retries = sorted([s for s in summary if "retries" in s["groups"]], key=lambda s: s["config"]["retries"])
    if retries:
        lines += ["Аналитика и эксперименты позволяют сопоставить снижение риска FAILED с числом "
                  "дополнительных вызовов при повторах. Для больших лимитов событий FAILED мало; "
                  "преимущество между соседними большими лимитами по одним наблюдаемым нулям не устанавливается. "
                  "Число повторов нельзя объявить достаточным без заданной допустимой вероятности FAILED.", ""]
    lines += ["## Артефакты и воспроизведение", "",
              "- manifest.json: сценарии, базовый seed, версии среды и SHA-256 исходников.",
              "- replicas/: полная конфигурация, seed и результат каждой реплики.",
              "- replicas.csv: метрики отдельных реплик.",
              "- summary.json и summary.csv: агрегаты и интервалы между репликами.",
              "- figures/: графики PNG и SVG.", "",
              f"SHA-256 исходников: `{manifest['provenance']['source_sha256']}`.", ""]
    for name, label in (("load", "Время и загрузка"), ("queues", "Очереди"),
                        ("payment", "Отказы оплаты"), ("retries", "Повторы"),
                        ("interaction", "Совместное влияние")):
        if (output / "figures" / f"{name}.png").exists():
            lines += [f"![{label}](figures/{name}.png)", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def generate(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    export_csv(output, manifest, summary)
    plots(output, summary)
    report(output, manifest, summary)

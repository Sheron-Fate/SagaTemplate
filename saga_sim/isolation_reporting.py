"""Exports for the shared-record experiment; legacy plots stay separate."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


LABELS = {'none': 'Без защиты', 'semantic': 'Семантическая блокировка'}


def rows(summary):
    fields = ['inventory.stale_writes', 'inventory.dirty_reads',
              'inventory.inconsistent_writes', 'inventory.absolute_reservation_error',
              'inventory.mean_lock_wait_s', 'inventory.retained_failed_locks',
              'proportions.ACTIVE', 'proportions.FAILED', 'lifetime.p95_s']
    result = []
    for s in summary:
        c, metrics = s['config'], s['metrics']
        r = {'mode': c['isolation'], 'keys': c['inventory_keys'],
             'rate': c['arrival_rate'], 'retries': c['retries'],
             'horizon_s': c['horizon'], 'warmup_s': c['warmup']}
        for field in fields:
            if field in metrics:
                for key in ('mean', 'ci95_low', 'ci95_high'):
                    r[f'{field}.{key}'] = metrics[field][key]
        result.append(r)
    return result


def generate(output):
    output = Path(output)
    summary = json.loads((output / 'summary.json').read_text())
    data = rows(summary)
    names = sorted(set().union(*(row.keys() for row in data)))
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(data)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    for name, field, ylabel in (
        ('conflicts', 'inventory.stale_writes', 'Записи по устаревшему значению'),
        ('active', 'proportions.ACTIVE', 'Доля ACTIVE на горизонте'),
        ('waiting', 'inventory.mean_lock_wait_s', 'Наблюдаемое ожидание блокировки, с')):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, retries in zip(axes, (0, 2)):
            for mode in ('none', 'semantic'):
                selected = sorted((s for s in summary if s['config']['isolation'] == mode
                                   and s['config']['retries'] == retries
                                   and s['config']['arrival_rate'] == 40),
                                  key=lambda s: s['config']['inventory_keys'])
                values = [s['metrics'][field] for s in selected]
                y = [v['mean'] for v in values]
                err = [max(0, v['ci95_high'] - v['mean']) for v in values]
                ax.errorbar([s['config']['inventory_keys'] for s in selected], y,
                            yerr=err, marker='o', capsize=4, label=LABELS[mode])
            ax.set(title=f'Повторы компенсаций: {retries}', xlabel='Количество товаров')
            ax.grid(alpha=.25)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(fontsize=8)
        fig.suptitle('Общие записи Inventory, λ = 40 заказов/с; 95% ДИ по репликам')
        fig.tight_layout()
        fig.savefig(figures / f'{name}.png', dpi=170)
        fig.savefig(figures / f'{name}.svg')
        plt.close(fig)
    lines = ['# Эксперимент с семантической блокировкой', '',
             '24 конфигурации: 2 режима × 3 количества товаров × 2 нагрузки × 2 лимита повторов.',
             'p3 = 0,20; вероятность отказа компенсации = 0,05. Другие параметры — в manifest.json.',
             'ДИ Стьюдента вычислены по независимым репликам. ACTIVE — цензурированные саги.',
             'Ожидание блокировки включает наблюдаемое ожидание ещё не допущенных саг; это не оценка полного ожидания.',
             'Остаточная ошибка счётчика относится ко всей системе, события — к измерительной когорте.', '',
             '| Режим | Товаров | λ | Повторы | Устаревших записей | ACTIVE, % | Удержанных FAILED-блокировок |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in data:
        lines.append(f"| {LABELS[r['mode']]} | {r['keys']} | {r['rate']:g} | {r['retries']} | "
                     f"{r['inventory.stale_writes.mean']:.1f} | {100*r['proportions.ACTIVE.mean']:.2f} | "
                     f"{r['inventory.retained_failed_locks.mean']:.2f} |")
    (output / 'report.md').write_text('\n'.join(lines)+'\n')
    return data

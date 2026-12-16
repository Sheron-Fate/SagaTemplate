"""Streamlit shell. Run: python3 -m streamlit run app.py."""
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

from saga_sim.config import Config, NAMES
from saga_sim.experiments import provenance, run_suite
from saga_sim.isolation_reporting import rows as isolation_rows
from saga_sim.simulation import Simulation

ROOT = Path(__file__).resolve().parent
MODES = {'Семантическая блокировка': 'semantic',
         'Общие записи без защиты': 'none', 'Исходная модель: независимые заказы': 'isolated'}
st.set_page_config(page_title='Saga — компенсирующие транзакции', page_icon='↩', layout='wide')
st.title('Модель компенсирующих транзакций Saga')
page = st.sidebar.radio('Раздел', ['Описание модели', 'Один прогон', 'Эксперименты', 'Результаты'], key='page')
st.sidebar.caption('Order → Inventory → Payment → Delivery')


def encoded(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')


def show_single(payload):
    result = payload['result']
    st.caption('Параметры выполненного прогона')
    st.json(payload['config'], expanded=False)
    columns = st.columns(4)
    for col, (name, value) in zip(columns, result['counts'].items()):
        col.metric(name, value)
    st.caption(f"Измерительная когорта: {result['n']} заказов. Время жизни — только для терминальных исходов.")
    st.bar_chart(pd.DataFrame({'Количество': result['counts']}))
    a, b = st.columns(2)
    with a:
        st.subheader('Обслуживание')
        st.dataframe(pd.DataFrame(result['services']).T, width='stretch')
    with b:
        st.subheader('Согласованность общих записей')
        st.dataframe(pd.DataFrame([result['inventory']]).T.rename(columns={0: 'Значение'}), width='stretch')
        st.caption('Устаревшая запись — компенсация C2 после изменения записи другой операцией. '
                   'Ошибка резерва — расхождение счётчика с контрольным журналом. '
                   'Ожидание включает незавершённое ожидание на горизонте.')
    st.subheader('Временные характеристики, с')
    st.dataframe(pd.DataFrame({key: result[key] for key in ('lifetime', 'recovery', 'inconsistency')}).T)
    st.download_button('Скачать результат JSON', encoded(payload), 'saga_result.json', 'application/json')
    events = payload.get('events', [])
    if events:
        with st.expander(f'Журнал событий ({len(events)})'):
            st.dataframe(pd.DataFrame(events[:5000]), width='stretch')
            if len(events) > 5000:
                st.caption('Показаны первые 5000 событий; полный журнал доступен для скачивания.')
            st.download_button('Скачать журнал CSV', pd.DataFrame(events).to_csv(index=False).encode('utf-8-sig'),
                               'trace.csv', 'text/csv')


def show_summary(summary, directory=None):
    if not summary:
        st.info('Нет результатов.')
        return
    shared = all('isolation' in s.get('groups', []) for s in summary)
    if shared:
        frame = pd.DataFrame(isolation_rows(summary))
        st.caption('Контрмеры: none — без защиты, semantic — семантическая блокировка.')
    else:
        frame = pd.DataFrame([{
            'λ, 1/с': s['config']['arrival_rate'], 'p3': s['config']['failure_probs'][2],
            'Повторы': s['config']['retries'], 'Режим': s['config'].get('isolation', 'isolated'),
            'FAILED, %': 100*s['metrics']['proportions.FAILED']['mean'],
            'ACTIVE, %': 100*s['metrics']['proportions.ACTIVE']['mean'],
            'T95, с': s['metrics'].get('lifetime.p95_s', {}).get('mean')}
            for s in summary])
    st.dataframe(frame, width='stretch')
    st.download_button('Скачать таблицу CSV', frame.to_csv(index=False).encode('utf-8-sig'),
                       'summary.csv', 'text/csv')
    st.download_button('Скачать сводку JSON', encoded(summary), 'summary.json', 'application/json')
    st.caption('В JSON сохранены средние, 95% интервалы Стьюдента и число реплик. '
               'Нулевое число отказов не доказывает нулевой риск. '
               'При большой доле ACTIVE время жизни завершённых саг не характеризует всю когорту.')
    if directory:
        for path in sorted((directory / 'figures').glob('*.png')):
            st.image(str(path), caption=path.stem)


if page == 'Описание модели':
    st.subheader('Четыре шага и точка невозврата')
    st.table(pd.DataFrame([
        ['T1', 'Создание заказа', 'C1 — отмена заказа'],
        ['T2', 'Резервирование товара', 'C2 — снятие резерва'],
        ['T3', 'Оплата — точка невозврата', 'При отказе: C2 → C1'],
        ['T4', 'Доставка', 'Повторы до успеха или горизонта']],
        columns=['Шаг', 'Операция', 'Восстановление']))
    st.markdown('**Выбранная контрмера — семантическая блокировка общей записи товара.** '
                'Она захватывается перед T2 и удерживается до завершения Saga или успешного снятия '
                'резерва с завершением компенсаций. При FAILED с оставшимся резервом запись остаётся '
                'заблокированной. Автоматическое восстановление таких записей не моделируется.')
    st.write('Inventory хранит число активных резервов по товару. T2 увеличивает счётчик, C2 и успешная '
             'T4 уменьшают его. Остатки склада, пополнение и отказы из-за нехватки товара не моделируются. '
             'Локальные операции атомарны. Без защиты C2 восстанавливает значение, сохранённое до T2, и может затереть изменения других саг. '
             'Контрольный журнал владельцев резервов выявляет ошибки и не участвует в управлении.')
    st.info('Сначала выполните короткий прогон. Для сравнения контрмер используйте серию экспериментов '
            'или откройте готовые результаты. Исходные исследования независимых заказов доступны отдельно.')
    st.code('python3 -m streamlit run app.py', language='bash')
elif page == 'Один прогон':
    with st.form('single'):
        c1, c2, c3 = st.columns(3)
        with c1:
            mode = st.selectbox('Контроль согласованности', list(MODES), key='mode')
            rate = st.number_input('Интенсивность, заказов/с', .1, 200., 20., key='rate')
            keys = st.number_input('Количество товаров', 1, 1000, 20, key='keys')
        with c2:
            horizon = st.number_input('Горизонт, с', 1., 3600., 60., key='horizon')
            warmup = st.number_input('Разгон, с', 0., 3599., 5., key='warmup')
            seed = st.number_input('Seed', 0, 2147483647, 20261206, key='seed')
        with c3:
            p3 = st.slider('Вероятность отказа оплаты', 0., 1., .05, key='p3')
            q = st.slider('Вероятность отказа компенсации', 0., 1., .05, key='q')
            retries = st.number_input('Повторы каждой компенсации', 0, 10, 2, key='retries')
        with st.expander('Параметры сервисов и повторов'):
            cols = st.columns(4)
            channels, means, probs = [], [], []
            for i, (col, name) in enumerate(zip(cols, NAMES)):
                with col:
                    channels.append(st.number_input(f'Каналы {name}', 1, 64, Config().channels[i]))
                    means.append(st.number_input(f'Обслуживание {name}, с', .001, 10., Config().service_means[i], format='%.3f'))
                    if i != 2:
                        probs.append(st.slider(f'Отказ {name}', 0., 1., Config().failure_probs[i]))
                    else:
                        probs.append(p3)
            retry_delay = st.number_input('Задержка повтора, с', .0, 10., .2)
            timeout = st.number_input('Таймаут обслуживания, с', .001, 30., 1.)
            broker = st.number_input('Средняя задержка одного сообщения, с', .0, 1., .005, format='%.3f')
            cv = st.number_input('Коэффициент вариации обслуживания', .0, 3., .5)
        trace = st.checkbox('Сохранить подробный журнал', value=False, key='trace')
        submitted = st.form_submit_button('Запустить модель')
    if submitted:
        if warmup >= horizon:
            st.error('Разгон должен быть меньше горизонта.')
        elif trace and rate*horizon > 10000:
            st.error('Для подробного журнала уменьшите произведение интенсивности и горизонта до 10 000.')
        else:
            cfg = Config(arrival_rate=rate, isolation=MODES[mode], inventory_keys=keys,
                         horizon=horizon, warmup=warmup, failure_probs=tuple(probs),
                         compensation_failure=q, retries=retries, channels=tuple(channels),
                         service_means=tuple(means), retry_delay=retry_delay, timeout=timeout,
                         broker_mean=broker, cv=cv)
            with st.spinner('Выполняется моделирование…'):
                model = Simulation(cfg, seed=seed, trace=trace)
                result = model.run()
                st.session_state.single_result = {'config': cfg.to_dict(), 'seed': seed,
                    'provenance': provenance(), 'result': result, 'events': model.events}
    if 'single_result' in st.session_state:
        show_single(st.session_state.single_result)
    else:
        st.info('Задайте параметры и нажмите «Запустить модель».')
elif page == 'Эксперименты':
    st.write('Реплики независимы. Серия сохраняется на диск; повторное открытие результатов не запускает расчёт.')
    with st.form('suite'):
        suite_name = st.selectbox('План эксперимента', ['Сравнение контрмер — 24 сценария', 'Исходное исследование — 22 сценария'])
        a, b, c = st.columns(3)
        replicas = a.number_input('Число реплик', 2, 30, 10, key='replicas')
        horizon = b.number_input('Горизонт серии, с', 1., 3600., 300., key='suite_horizon')
        warmup = c.number_input('Разгон серии, с', .0, 3599., 30., key='suite_warmup')
        workers = a.number_input('Параллельные процессы', 1, 8, 2, key='workers')
        seed = b.number_input('Seed серии', 0, 2147483647, 20261206, key='suite_seed')
        start = st.form_submit_button('Выполнить серию')
    st.caption('Контрмеры: 1, 5, 20 товаров; 10 и 40 заказов/с; 0 и 2 повтора; '
               'отказ оплаты 20%, отказ компенсации 5%. Исходное исследование использует независимые заказы.')
    if start:
        if warmup >= horizon:
            st.error('Разгон должен быть меньше горизонта.')
        else:
            output = ROOT / 'output' / 'ui' / (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
            suite = 'isolation' if suite_name.startswith('Сравнение') else 'all'
            bar = st.progress(0.)
            try:
                with st.spinner('Считаются независимые реплики…'):
                    _, summary = run_suite(output, suite, replicas, workers, seed,
                        replace(Config(), horizon=horizon, warmup=warmup),
                        progress=lambda done, total: bar.progress(done/total, text=f'Готово {done} из {total}'))
                    if suite == 'isolation':
                        from saga_sim.isolation_reporting import generate
                    else:
                        from saga_sim.reporting import generate
                    generate(output)
                st.session_state.suite_result = (summary, str(output))
                st.success('Серия завершена')
            except (ValueError, OSError, RuntimeError) as error:
                st.error(f'Не удалось завершить серию: {error}')
    if 'suite_result' in st.session_state:
        summary, directory = st.session_state.suite_result
        show_summary(summary, Path(directory))
else:
    paths = sorted((ROOT / 'output').glob('**/summary.json'))
    if paths:
        selected = st.selectbox('Сохранённая серия', paths, format_func=lambda p: str(p.parent.relative_to(ROOT)))
        summary = json.loads(selected.read_text())
        manifest_path = selected.parent / 'manifest.json'
        if manifest_path.exists():
            with st.expander('Параметры и происхождение результатов'):
                st.json(json.loads(manifest_path.read_text()))
        show_summary(summary, selected.parent)
    else:
        st.info('Готовых серий пока нет. Откройте раздел «Эксперименты».')

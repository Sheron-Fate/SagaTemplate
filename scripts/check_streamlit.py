"""Integration check: Streamlit forms, navigation and a 48-job short suite."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT = Path(__file__).resolve().parents[1]
a = AppTest.from_file(str(ROOT/'app.py'), default_timeout=60).run()
assert not a.exception, a.exception
a.radio(key='page').set_value('Один прогон').run()
a.number_input(key='horizon').set_value(2.)
a.number_input(key='warmup').set_value(0.)
a.checkbox(key='trace').set_value(True)
a.button[0].click().run()
assert not a.exception, a.exception
assert a.session_state['single_result']['config']['isolation']=='semantic'
assert a.session_state['single_result']['result']['inventory']['stale_writes']==0
saved = a.session_state['single_result']
a.radio(key='page').set_value('Описание модели').run()
a.radio(key='page').set_value('Один прогон').run()
assert a.session_state['single_result']==saved
# Invalid parameters must not overwrite an existing valid result.
a.number_input(key='horizon').set_value(1.)
a.number_input(key='warmup').set_value(2.)
a.button[0].click().run()
assert len(a.error)==1
assert a.session_state['single_result']==saved
a.radio(key='page').set_value('Результаты').run()
assert not a.exception, a.exception
print('PASS: navigation, real simulation, persistence, invalid input, saved results')

a = AppTest.from_file(str(ROOT/'app.py'), default_timeout=120).run()
a.radio(key='page').set_value('Эксперименты').run()
a.number_input(key='suite_horizon').set_value(1.)
a.number_input(key='suite_warmup').set_value(0.)
a.number_input(key='replicas').set_value(2)
a.number_input(key='workers').set_value(1)
a.button[0].click().run(timeout=120)
assert not a.exception, a.exception
assert not a.error, a.error
summary, directory = a.session_state['suite_result']
assert len(summary)==24
assert len(list((Path(directory)/'replicas').glob('*.json')))==48
assert len(list((Path(directory)/'figures').glob('*.png')))==3
assert len(a.success)==1
print('PASS: UI launches all 48 jobs, persists results and renders figures:', directory)

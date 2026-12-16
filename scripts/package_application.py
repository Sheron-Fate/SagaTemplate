"""Package the runnable application and both generations of research data."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'output/coursework/Saga_electronic_appendix.zip'


def main():
    paths = [ROOT / name for name in ('app.py', 'README.md', 'requirements.txt', 'pyproject.toml',
                                      '.streamlit/config.toml', 'scripts/check_streamlit.py',
                                      'scripts/package_application.py', 'output/source-snapshot.zip')]
    for name in ('saga_sim', 'tests', 'configs', 'docs', 'output/research', 'output/pilot',
                 'output/validation', 'output/validation-current', 'output/demo',
                 'output/isolation', 'output/isolation-demo'):
        paths.extend(p for p in (ROOT / name).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix != '.pyc' and p.name != '.DS_Store')
    paths = sorted(set(paths))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(TARGET, 'w', compression=ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, 'Saga_project/' + str(p.relative_to(ROOT)))
        z.writestr('Saga_project/checksums.json', json.dumps(hashes, ensure_ascii=False, indent=2))
    with ZipFile(TARGET) as z:
        assert z.testzip() is None
        for name, digest in hashes.items():
            assert hashlib.sha256(z.read('Saga_project/'+name)).hexdigest() == digest
    print(TARGET, 'files:', len(paths)+1, 'bytes:', TARGET.stat().st_size)


if __name__ == '__main__':
    main()

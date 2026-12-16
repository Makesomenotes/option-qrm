"""Run all QRM checks with one interpreter, streaming child stdout and stderr."""
import argparse
import csv
import math
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent


def standard_seed_file(path):
    """Recognize a complete 34-IV, 2000-window CSV from simulation.py."""
    if not path.is_file():
        return False
    try:
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        cols = ['iv','zeta','p','lower','upper','actual_up','pred_up']
        return (len(rows) == 34 and
                sorted(round(float(r['iv']), 8) for r in rows) == [i/100 for i in range(5,39)] and
                all(int(r['n']) == 2000 and all(math.isfinite(float(r[k])) for k in cols)
                    for r in rows))
    except (KeyError, ValueError, csv.Error):
        return False


def retry_stages(previous):
    log = (previous/'run.log').read_text()
    summaries = re.findall(r'Ошибки или пропуски: (нет|\[[0-9, ]*\])\. Лог:', log)
    if not summaries:
        raise ValueError('В run.log нет итоговой строки завершённого прогона')
    return [] if summaries[-1] == 'нет' else json.loads(summaries[-1])


def missing_inputs(repo, stage):
    if stage == 2:
        files = ['output/prediction/partitioned_0_prediction.csv', 'model/__init__.py',
                 'model/num_solver.py', 'model/toeplitz_matrix.py']
    elif stage == 4:
        files = ['output/prediction/syn_result1_prediction.csv']
    elif stage == 6:
        files = [f'resources/partitioned/partitioned_{i}.csv' for i in range(58)]
    else:
        files = []
    return [name for name in files if not (repo/name).is_file()]


def run(repo, root, selected, previous):
    out = root/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    seeds = out/'seed_check'
    seeds.mkdir()
    seed_paths = [seeds/f'seed_{i}.csv' for i in range(20,26)]
    common = ['repository.py','--repo',str(repo)]
    failed = []
    started = monotonic()
    with (out/'run.log').open('x', buffering=1) as log:
        def note(message):
            line = f'[{datetime.now():%H:%M:%S}] {message}'
            print(line,flush=True)
            print(line,file=log)

        def execute(arguments):
            command = [sys.executable,'-u',str(HERE/arguments[0]), *map(str,arguments[1:])]
            with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,errors='replace') as proc:
                try:
                    for line in proc.stdout:
                        print(line,end='',flush=True)
                        print(line,end='',file=log)
                    return proc.wait()
                except KeyboardInterrupt:
                    if proc.poll() is None:
                        proc.terminate()
                    raise

        def simulations():
            for index,path in enumerate(seed_paths,1):
                seed = index+19
                candidates = [root/'seed_check'/path.name, HERE/'seed_check'/path.name]
                if previous is not None:
                    candidates.insert(0, previous/'seed_check'/path.name)
                if seed==20:
                    candidates.append(HERE/'simulation.csv')
                cached = next((p for p in candidates if standard_seed_file(p)),None)
                if cached:
                    shutil.copyfile(cached,path)
                    note(f'Seed {seed} ({index}/6): использован {cached}')
                else:
                    note(f'Seed {seed} ({index}/6): расчёт')
                    code = execute(['simulation.py','--seed',seed,'--output',path])
                    if code:
                        return code
            return 0

        stages = [
            ('Сверка решателей', [*common,'check-solvers','--output',out/'solver_check.csv']),
            ('Сверка VICI', [*common,'vici','--output',out/'vici.csv']),
            ('Симуляции seed 20–25', None),
            ('Рисунок 3 и архивные окна', [*common,'figure3','--simulations',*seed_paths,'--output',out/'fig3_check']),
            ('Выбор α на синтетике', [*common,'synthetic-alpha','--output',out/'synthetic_compare']),
            ('Два решателя на рынке', [*common,'compare-market','--output',out/'market_compare']),
        ]
        note(f'Результаты: {out}. Python: {sys.executable}. Репозиторий: {repo}')
        if previous:
            note(f'Повтор этапов {selected} из {previous}')
        for index,(name,command) in enumerate(stages,1):
            if index not in selected:
                continue
            note(f'[{index}/{len(stages)}] {name}')
            missing = missing_inputs(repo, index)
            if missing:
                note(f'Этап {index}: в {repo} отсутствует файлов: {len(missing)} '
                     f'(например, {missing[0]}). Распакуйте полный архив или укажите --repo.')
                failed.append(index)
                continue
            if index==4 and 3 in failed:
                note('Пропуск: этап симуляций не завершён')
                failed.append(index)
                continue
            begin = monotonic()
            try:
                if index == 4 and 3 not in selected:
                    code = simulations()
                    if code == 0:
                        code = execute(command)
                else:
                    code = simulations() if command is None else execute(command)
            except KeyboardInterrupt:
                note(f'Прервано пользователем на этапе {index}.')
                raise
            if code:
                failed.append(index)
                note(f'Этап {index}: ОШИБКА (код {code}); продолжаем независимые проверки.')
            else:
                note(f'Этап {index}: готово за {monotonic()-begin:.0f} с.')
        note(f'Завершено успешно {len(selected)-len(failed)}/{len(selected)} за {monotonic()-started:.0f} с. '
             f'Ошибки или пропуски: {failed or "нет"}. Лог: {out/"run.log"}')
    return int(bool(failed))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=HERE/'author_reference')
    parser.add_argument('--output',type=Path,default=HERE/'output')
    parser.add_argument('--retry', type=Path, metavar='RUN_DIR',
                        help='Повторить этапы с ошибками из указанного завершённого прогона')
    args = parser.parse_args()
    try:
        selected = retry_stages(args.retry) if args.retry else list(range(1, 7))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not selected:
        print('Все этапы указанного прогона уже завершились успешно.')
        sys.exit(0)
    sys.exit(run(args.repo.resolve(),args.output.resolve(),selected,args.retry))

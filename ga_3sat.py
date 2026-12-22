import csv
import itertools
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

MODE = 'main'  # 'smoke' / 'pilot' / 'main'
BASE_SEED = 20261222
CONFIGS = {
    'smoke': dict(sizes=[10], alphas=[3.0], instances=1, repeats=1,
                  budget_coeff=5, population=10, restarts=2),
    'pilot': dict(sizes=[20, 40], alphas=[3.0, 4.2], instances=3, repeats=5,
                  budget_coeff=5, population=50, restarts=5),
    'main': dict(sizes=[20, 40, 60, 80], alphas=[3.0, 4.2],
                 instances=10, repeats=10, budget_coeff=5, population=50, restarts=5),
}
# ==============================================================

ALGORITHMS = ('ga_full', 'ga_no_crossover', 'ga_no_restarts',
              'ga_offspring_only', 'random_search')


def planted(n, m, rng):
    """Hidden assignment is used only to generate satisfiable formulas."""
    witness = [rng.randrange(2) for _ in range(n)]
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), 3)
        while True:
            clause = tuple(v if rng.randrange(2) else -v for v in vs)
            if any(witness[abs(lit)-1] == int(lit > 0) for lit in clause):
                clauses.append(clause)
                break
    return clauses


def compile_clauses(clauses):
    return [tuple((abs(lit)-1, int(lit > 0)) for lit in c) for c in clauses]


def evaluate(x, compiled):
    # 3-SAT clauses contain exactly 3 literals. Score = number satisfied.
    return sum(x[i] == a or x[j] == b or x[k] == c
               for ((i, a), (j, b), (k, c)) in compiled)


def verify(x, clauses, n):
    """Independent, exact check of a proposed certificate."""
    if x is None or len(x) != n or any(b not in (0, 1) for b in x):
        return False
    for clause in clauses:
        if not any((bool(x[lit-1]) if lit > 0 else not bool(x[-lit-1]))
                   for lit in clause):
            return False
    return True


def tournament(pop, rng):
    return max((rng.choice(pop) for _ in range(3)), key=lambda z: z[1])[0]


def child_of(a, b, pc, rng):
    crossed = rng.random() < pc
    if crossed:
        k = rng.randrange(1, len(a))
        child = a[:k] + b[k:]
    else:
        child = list(rng.choice((a, b)))
    pm = 1 / len(child)
    child = [1-bit if rng.random() < pm else bit for bit in child]
    return child, ('crossover_then_mutation' if crossed else 'copy_then_mutation')


def search(clauses, n, budget, population, restarts, algorithm, seed):
    """Every fresh candidate evaluation consumes one unit, including restarts."""
    compiled = compile_clauses(clauses)
    rng = random.Random(seed)
    t0 = time.perf_counter()
    evaluations, best = 0, 0
    certificate = None
    origin = ''
    def assess(x, source):
        nonlocal evaluations, best, certificate, origin
        fitness = evaluate(x, compiled)
        evaluations += 1
        best = max(best, fitness)
        if fitness == len(clauses):
            if not verify(x, clauses, n):
                raise RuntimeError('Fitness and independent verifier disagree.')
            certificate, origin = x[:], source
        return fitness

    if algorithm == 'random_search':
        while evaluations < budget and certificate is None:
            assess([rng.randrange(2) for _ in range(n)], 'random_sample')
    else:
        R = 1 if algorithm == 'ga_no_restarts' else restarts
        pc = 0.0 if algorithm == 'ga_no_crossover' else 0.9
        quota, remainder = divmod(budget, R)
        for r in range(R):
            stop_at = evaluations + quota + int(r < remainder)
            pop = []
            for _ in range(min(population, stop_at - evaluations)):
                x = [rng.randrange(2) for _ in range(n)]
                pop.append((x, assess(x, 'initial_population')))
                if certificate is not None:
                    break
            while evaluations < stop_at and certificate is None:
                offspring = []
                for _ in range(min(population, stop_at - evaluations)):
                    a, b = tournament(pop, rng), tournament(pop, rng)
                    x, source = child_of(a, b, pc, rng)
                    offspring.append((x, assess(x, source)))
                    if certificate is not None:
                        break
                if certificate is not None:
                    break
                # Full GA: parents + children compete; best N survive.
                # Offspring-only variant: no direct survival of parents.
                pool = offspring if algorithm == 'ga_offspring_only' else pop + offspring
                rng.shuffle(pool)  # fair random tie-breaking
                pop = sorted(pool, key=lambda z: z[1], reverse=True)[:population]
            if certificate is not None:
                break
    assert 0 < evaluations <= budget
    assert certificate is not None or evaluations == budget
    assert (best == len(clauses)) == (certificate is not None)
    return dict(success=int(certificate is not None), evaluations=evaluations,
                best_fitness=best, best_fraction=best/len(clauses),
                valid_output=int(certificate is not None),
                certificate=''.join(map(str, certificate)) if certificate is not None else '',
                success_origin=origin, wall_time_ms=round((time.perf_counter()-t0)*1000, 3))


def self_test():
    # All eight clauses over three variables: each excludes one assignment.
    unsat = [tuple(s*v for s, v in zip(signs, (1, 2, 3)))
             for signs in itertools.product((-1, 1), repeat=3)]
    sat = [(1, 2, 3), (-1, -2, 3), (1, -2, -3)]
    for clauses, expected in ((unsat, False), (sat, True)):
        compiled = compile_clauses(clauses)
        results = []
        for bits in itertools.product((0, 1), repeat=3):
            ok = verify(bits, clauses, 3)
            assert ok == (evaluate(bits, compiled) == len(clauses))
            results.append(ok)
        assert any(results) == expected
    for alg in ALGORITHMS:
        result = search(unsat, 3, 53, 7, 3, alg, 42)
        assert result['success'] == 0 and result['evaluations'] == 53
        assert result['certificate'] == ''
        result = search(sat, 3, 100, 7, 3, alg, 42)
        assert result['success'] == 1
        assert verify([int(b) for b in result['certificate']], sat, 3)
    print('Self-test PASSED (SAT, UNSAT, verifier, exact budget).', flush=True)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['n'], row['alpha'], row['algorithm'])].append(row)
    result = []
    for (n, alpha, alg), group in sorted(groups.items()):
        successes = [r for r in group if r['success']]
        result.append(dict(n=n, alpha=alpha, algorithm=alg, runs=len(group),
                           successes=len(successes), success_rate=len(successes)/len(group),
                           mean_evaluations=statistics.mean(r['evaluations'] for r in group),
                           mean_success_evaluations=(statistics.mean(r['evaluations'] for r in successes)
                                                     if successes else ''),
                           mean_best_fraction=statistics.mean(r['best_fraction'] for r in group)))
    return result


def main():
    self_test()
    if MODE not in CONFIGS:
        raise ValueError("MODE must be 'smoke', 'pilot', or 'main'.")
    cfg = CONFIGS[MODE]
    # Save next to the .py file, not the potentially different Spyder working directory.
    out = Path(__file__).resolve().parent / 'results' / MODE
    formula_dir = out / 'formulas'
    formula_dir.mkdir(parents=True, exist_ok=True)
    (out / 'config.txt').write_text(json.dumps(dict(mode=MODE, base_seed=BASE_SEED, **cfg),
                                               indent=2), encoding='utf-8')
    rows = []
    total = len(cfg['sizes'])*len(cfg['alphas'])*cfg['instances']*cfg['repeats']*len(ALGORITHMS)
    print(f'Mode: {MODE}; total runs: {total}; output: {out}', flush=True)
    for n in cfg['sizes']:
        for alpha in cfg['alphas']:
            m = round(alpha*n)
            budget = cfg['budget_coeff']*n*n
            for inst in range(cfg['instances']):
                fseed = BASE_SEED + n*1_000_000 + round(alpha*100)*1_000 + inst
                clauses = planted(n, m, random.Random(fseed))
                instance_id = f'n{n}_a{round(alpha*100)}_i{inst}'
                cnf = formula_dir / (instance_id + '.cnf')
                cnf.write_text(f'p cnf {n} {m}\n' + ''.join(' '.join(map(str,c))+' 0\n' for c in clauses), encoding='utf-8')
                for ai, alg in enumerate(ALGORITHMS):
                    for rep in range(cfg['repeats']):
                        seed = fseed*1_000_003 + ai*10_000 + rep
                        stats = search(clauses, n, budget, cfg['population'], cfg['restarts'], alg, seed)
                        rows.append(dict(instance_id=instance_id, n=n, clauses=m, alpha=alpha,
                                         formula_seed=fseed, algorithm=alg, seed=seed, repeat=rep,
                                         budget=budget, population=cfg['population'],
                                         restarts=0 if alg=='random_search' else (1 if alg=='ga_no_restarts' else cfg['restarts']),
                                         **stats, formula_path=str(cnf.relative_to(out))))
                print(f'Completed {len(rows)}/{total} runs ({instance_id})', flush=True)
                # Checkpoint after each formula; partial results are not final data.
                write_csv(out / 'runs.csv', rows)
                write_csv(out / 'summary.csv', summarize(rows))
    print('\nDONE. Results:', flush=True)
    print(out / 'runs.csv', flush=True)
    print(out / 'summary.csv', flush=True)
    for r in summarize(rows):
        print(f"n={r['n']:3d} alpha={r['alpha']:.1f} {r['algorithm']:20s} success={r['successes']}/{r['runs']} ({r['success_rate']:.1%})", flush=True)


if __name__ == '__main__':
    main()

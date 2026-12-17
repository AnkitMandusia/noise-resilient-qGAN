"""Rerun the experiments from PyTorch_qGAN.ipynb outside Colab, one process per run.

Usage: python run_experiments.py [workers]
Each run writes results/<model>_p<noise>_seed<seed>.json; finished runs are skipped.
"""
import contextlib, io, json, os, sys, tempfile, time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
EPOCHS = 500
MODELS = {  # name: (objective, generator, EfficientSU2 reps)
    'QCNN_WGAN-GP': ('wgan', 'qcnn', None),
    'EffSU2_WGAN-GP_R4': ('wgan', 'effsu2', 4),
    'EffSU2_WGAN-GP_R6': ('wgan', 'effsu2', 6),
    'EffSU2_WGAN-GP_R8': ('wgan', 'effsu2', 8),
    'QCNN_Q-MMD-GAN': ('qmmd', 'qcnn', None),
    'EffSU2_Q-MMD-GAN_R6': ('qmmd', 'effsu2', 6),
    'EffSU2_Q-MMD-GAN_R8': ('qmmd', 'effsu2', 8),
    'Classical_WGAN-GP': ('cwgan', 'classical', None),
    'Classical_MMD-GAN': ('cmmd', 'classical', None),
}
NOISELESS = [m for m in MODELS if m != 'EffSU2_Q-MMD-GAN_R8']
NOISY = ['QCNN_WGAN-GP', 'EffSU2_WGAN-GP_R8', 'QCNN_Q-MMD-GAN', 'EffSU2_Q-MMD-GAN_R8']

def run(job):
    model, p_error, seed = job
    path = OUT / f'{model}_p{p_error}_seed{seed}.json'
    if path.exists():
        return path.name
    os.environ['MPLBACKEND'] = 'Agg'
    import torch
    torch.set_num_threads(1)
    nb = json.loads((HERE / 'PyTorch_qGAN.ipynb').read_text())
    ns = {'__name__': 'nb'}
    for i in (3, 4):  # metrics cell and main code cell; the experiments are guarded by __main__
        exec(compile(''.join(nb['cells'][i]['source']), f'cell{i}', 'exec'), ns)
    prob, grid, _ = ns['get_target_distribution']()
    ns['setup_environment'](seed)
    kind, gen, reps = MODELS[model]
    options = {}
    if p_error:
        from qiskit_aer.noise import NoiseModel, depolarizing_error
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(depolarizing_error(p_error, 2), ['cx'])
        options = {'backend_options': {'noise_model': noise}}
    sampler = ns['Sampler'](seed=seed, options=options)
    if gen == 'classical':
        generator = ns['ClassicalGenerator'](input_size=10, output_size=64)
    else:
        qc = ns['create_qcnn_ansatz'](6) if gen == 'qcnn' else ns['create_efficient_su2_ansatz'](6, reps=reps)
        qc = qc.decompose()
        qnn = ns['SamplerQNN'](circuit=qc, sampler=sampler, input_params=[], weight_params=qc.parameters,
                               sparse=False, gradient=ns['ParamShiftSamplerGradient'](sampler=sampler))
        generator = ns['TorchConnector'](qnn, ns['algorithm_globals'].random.random(qc.num_parameters))
    start = time.time()
    with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as ck:
        common = dict(n_epochs=EPOCHS, checkpoint_dir=ck, model_name='m')
        if kind == 'wgan':
            history, final = ns['train_wgan_gp'](generator, ns['Discriminator'](2), prob, grid, **common)
        elif kind == 'cwgan':
            history, final = ns['train_classical_wgan_gp'](generator, ns['ClassicalDiscriminator'](64), prob, **common)
        else:
            kernel = ns['create_quantum_kernel'](sampler) if kind == 'qmmd' else None
            history, final = ns['train_mmd_gan'](generator, prob, grid, kernel, is_classical=kind == 'cmmd', lr=0.001, **common)
    last = history.iloc[-1]
    result = dict(model=model, p_error=p_error, seed=seed, epochs=len(history), seconds=round(time.time() - start),
                  **{k: float(last[k]) for k in ('ws_dist', 'rel_entropy', 'ks_stat')})
    path.write_text(json.dumps(result))
    return path.name

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    jobs = [(m, 0.0, 42 + i) for m in NOISELESS for i in range(20)]
    jobs += [(m, 0.02, 42 + i) for m in NOISY for i in range(5)]
    jobs.sort(key=lambda j: (j[1] == 0, 'EffSU2' not in j[0]))  # slowest first
    with get_context('spawn').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4, maxtasksperchild=1) as pool:
        for n, name in enumerate(pool.imap_unordered(run, jobs), 1):
            print(f'{n}/{len(jobs)} {name}', flush=True)

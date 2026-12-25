"""Probes of the audit before the release for the findings on the models and the estimators (a scratch script, run
from the root of the repository). Each part prints what the library returns."""
import warnings
import numpy as np, torch, torch.nn as nn
import neural_mi as nmi

Q = dict(show_progress=False, verbose=False)
D = '/private/tmp/claude-505/s/376931306150/scratchpad/audit/verify/nets/'
T1 = nmi.Training(max_epochs=1)

def run(label, f, keep=None):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            r = f(); print(f"   {label}: runs" + ('' if r is None or not isinstance(r, str) else ' | ' + r))
        except Exception as e:
            r = None; print(f"   {label}: STOPS {type(e).__name__}: {' '.join(str(e).split())[:330]}")
    for w in rec:
        t = ' '.join(str(w.message).split())
        if keep is not None and any(k in t for k in keep): print('      WARNS:', t[:330])
    return r

rng = np.random.default_rng(0)

print("M0, M2, M18. extract_embeddings")
def train(x, y, tag, **model):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nmi.mi(x, y, training=nmi.Training(max_epochs=2), model=nmi.Model(embedding_dim=4, hidden_dim=16, **model),
               output=nmi.Output(save_best_model_path=D + tag + '.pt'), device='cpu', seed=1, **Q)
    return D + tag + '.pt'
x = rng.standard_normal((300, 4)).astype('float32'); y = x + rng.standard_normal((300, 4)).astype('float32')
p = train(x, y, 'c4')
warnings.simplefilter('ignore')
a0, _ = nmi.extract_embeddings(p, x[:5], y[:5])
print("   a network of 4 channels, rows of 4 channels:", a0.shape)
run("the same network, rows of 1 channel in x", lambda: str(nmi.extract_embeddings(p, x[:5, :1], y[:5])[0].shape))
a1 = run("model=nmi.Model(activation='tanh') on a network that was trained with the default activation", lambda: nmi.extract_embeddings(p, x[:5], y[:5], model=nmi.Model(activation='tanh')))
if a1 is not None: print("      largest change of an embedding:", round(float(np.abs(np.asarray(a0) - np.asarray(a1[0])).max()), 3))
x3 = rng.standard_normal((300, 2, 8)).astype('float32'); y3 = x3 + rng.standard_normal((300, 2, 8)).astype('float32')
p3 = train(x3, y3, 'w8')
run("a network of rows (n, 2, 8), given rows (5, 16)", lambda: str(nmi.extract_embeddings(p3, x3[:5].reshape(5, 16), y3[:5].reshape(5, 16))[0].shape))
x1 = rng.standard_normal((300, 1, 8)).astype('float32'); y1 = x1 + rng.standard_normal((300, 1, 8)).astype('float32')
p1 = train(x1, y1, 't8')
run("a network of rows (n, 1, 8), given x as (5, 8, 1)", lambda: str(nmi.extract_embeddings(p1, x1[:5].transpose(0, 2, 1), y1[:5])[0].shape))

print("M1, M3. the estimators without a network on float64 rows with a constant channel that is not 0")
from neural_mi.estimators import gaussian_mi, ksg_mi
n = 2000
xa = np.column_stack([rng.standard_normal(n), np.full(n, 0.1)]); ya = np.column_stack([rng.standard_normal(n), np.full(n, 0.3)])
run("gaussian_mi on independent noise with the constant channels", lambda: f"{float(gaussian_mi(xa, ya)):.4f} nats")
run("gaussian_mi without the constant channels", lambda: f"{float(gaussian_mi(xa[:, :1], ya[:, :1])):.4f} nats")
run("gaussian_mi on the same rows as float32", lambda: f"{float(gaussian_mi(xa.astype('float32'), ya.astype('float32'))):.4f} nats")
run("ksg_mi with the constant channels", lambda: f"{float(ksg_mi(xa, ya)):.4f} nats")
run("ksg_mi without the constant channels", lambda: f"{float(ksg_mi(xa[:, :1], ya[:, :1])):.4f} nats")
run("nmi.mi(..., estimator=Estimator('gaussian')) with the constant channels", lambda: f"{nmi.mi(xa, ya, estimator=nmi.Estimator('gaussian'), **Q).estimate:.4f} bits")

print("M4-M6, M13-M17. settings of a model that are accepted")
img = rng.standard_normal((200, 1, 6, 6)).astype('float32'); rows = rng.standard_normal((200, 3, 16)).astype('float32')
run("Model(use_decoder=True) on rows (200, 1, 6, 6)", lambda: nmi.mi(img, img + 0.1, model=nmi.Model(use_decoder=True), training=T1, device='cpu', seed=1, **Q) and None)
run("Model(encoder='tcn', kernel_size=1)", lambda: nmi.mi(rows, rows + 0.1, model=nmi.Model(encoder='tcn', kernel_size=1), training=T1, device='cpu', seed=1, **Q) and None)
run("Model(encoder='transformer', hidden_dim=15, n_heads=3)", lambda: nmi.mi(rows, rows + 0.1, model=nmi.Model(encoder='transformer', hidden_dim=15, n_heads=3), training=T1, device='cpu', seed=1, **Q) and None)
run("Model(encoder='transformer', hidden_dim=16, n_heads=4)", lambda: nmi.mi(rows, rows + 0.1, model=nmi.Model(encoder='transformer', hidden_dim=16, n_heads=4), training=T1, device='cpu', seed=1, **Q) and None)
run("sweep_grid={'activation': [None, 'relu']}", lambda: nmi.mi(x, y, training=T1, sweep_grid={'activation': [None, 'relu']}, device='cpu', seed=1, **Q) and None)
run("Model(encoder_y='deepsets', hidden_dim_y=[32, 16])", lambda: nmi.mi(rows, rows + 0.1, model=nmi.Model(encoder_y='deepsets', hidden_dim_y=[32, 16]), training=T1, device='cpu', seed=1, **Q) and None)
run("Model(encoder_y='foo')", lambda: nmi.mi(x, y, model=nmi.Model(encoder_y='foo'), training=T1, device='cpu', seed=1, **Q) and None)
run("Model(encoder='gru') on rows of two dimensions", lambda: nmi.mi(x, y, model=nmi.Model(encoder='gru'), training=T1, device='cpu', seed=1, **Q) and None)
run("Model(encoder='linear')", lambda: nmi.mi(x, y, model=nmi.Model(encoder='linear'), training=T1, device='cpu', seed=1, **Q) and None)
run("Model(critic='concat', max_rows_at_once=7)", lambda: nmi.mi(x, y, model=nmi.Model(critic='concat', max_rows_at_once=7), training=T1, device='cpu', seed=1, **Q) and None, keep=['max_rows_at_once', 'no effect'])
from neural_mi.models.embeddings import LRUEncoder, BaseEncoder
enc = LRUEncoder(3, 8, 4, n_layers=1, dropout=1.0); enc.train()
print("   LRUEncoder(dropout=1.0) in training:", enc(torch.randn(2, 3, 5)).detach().numpy().round(3).tolist()[0])

print("M9. smile_lower_bound(clip=-1.0) in a direct call")
from neural_mi.estimators.bounds import smile_lower_bound
s = torch.randn(16, 16, generator=torch.Generator().manual_seed(0))
run("default clip", lambda: f"{float(smile_lower_bound(s)):.3f}")
run("clip=-1.0", lambda: f"{float(smile_lower_bound(s, clip=-1.0)):.3f}")

print("M10. the note on the first layer")
import logging, io
from neural_mi.messages import logger
buf = io.StringIO(); h = logging.StreamHandler(buf); logger.addHandler(h); lvl = logger.level; logger.setLevel(logging.INFO)
wide = rng.standard_normal((200, 48)).astype('float32')
for label, kw in (("n_layers=0, hidden_dim=1000, embedding_dim=2 on 48 inputs", dict(model=nmi.Model(n_layers=0, hidden_dim=1000, embedding_dim=2, warn_first_layer_parameters_above=10))),
                  ("encoder='cnn', hidden_dim=8 on rows (200, 3, 16)", dict(model=nmi.Model(encoder='cnn', hidden_dim=8, warn_first_layer_parameters_above=10)))):
    buf.truncate(0); buf.seek(0)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            d = (wide, wide + 0.1) if 'n_layers=0' in label else (rows, rows + 0.1)
            nmi.mi(*d, training=T1, device='cpu', seed=1, show_progress=False, verbose=True, **kw)
        except Exception as e: print("   STOPS", type(e).__name__, str(e)[:200])
    texts = [' '.join(str(w.message).split()) for w in rec] + [' '.join(l.split()) for l in buf.getvalue().split('\n')]
    print(f"   {label}:", [t[:230] for t in texts if 'inputs' in t and 'parameters' in t][:1])
logger.removeHandler(h); logger.setLevel(lvl)

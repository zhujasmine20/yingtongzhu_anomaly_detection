import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import average_precision_score, roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument('--silver', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
events = pd.read_csv(args.silver / 'events.csv', index_col='event_id')
names = [s.removesuffix('_degradation') for s in events.index]
window = 16
minimum_scale = 0.05
edges = [0, 500, 1000, 2000, 4000, 6400, 9600, 12801]
frequency = np.fft.rfftfreq(2560, 1 / 25600)
bands = [(frequency >= low) & (frequency < high) for low, high in zip(edges, edges[1:])]
hann = np.hanning(2560)[:, None]


def features(path):
    table = pq.ParquetFile(path).read(columns=['horizontal', 'vertical'], use_threads=False)
    signal = np.stack([table[k].to_numpy() for k in ['horizontal', 'vertical']], axis=1)
    assert signal.shape == (2560, 2) and np.isfinite(signal).all(), path
    x = signal.astype(float) - signal.mean(axis=0)
    rms = np.sqrt(np.mean(x**2, axis=0))
    peak = np.max(np.abs(x), axis=0)
    kurtosis = np.mean((x / np.maximum(rms, 1e-12))**4, axis=0)
    spectrum = np.abs(np.fft.rfft(x * hann, axis=0))**2
    energy = np.stack([spectrum[b].sum(axis=0) for b in bands], axis=0)
    relative_energy = energy / np.maximum(energy.sum(axis=0), 1e-12)
    t = np.log(np.r_[rms, peak, peak / np.maximum(rms, 1e-12), kurtosis] + 1e-12)
    f = np.log(relative_energy.ravel() + 1e-12)
    return np.r_[t, f]


def read_run(name):
    paths = sorted((args.silver / 'store' / ('device=' + name)).glob('*/*.parquet'), key=lambda p:p.stem)
    dates = pd.to_datetime([p.stem.split('_')[-1] for p in paths], format='%Y%m%dT%H%M%S%fZ', utc=True)
    x = np.stack([features(p) for p in paths])
    onset = pd.Timestamp(events.loc[name + '_degradation', 'start_time_utc'])
    end = pd.Timestamp(events.loc[name + '_degradation', 'end_time_utc'])
    assert dates.max() == end and onset in dates and (np.diff(dates.asi8) == 10_000_000_000).all()
    cuts = [max(18, int(len(x)*q)) for q in (.05, .10, .15)]
    reference, fitting_end, calibration_end = cuts
    med = np.median(x[:reference], axis=0)
    scale = 1.4826 * np.median(np.abs(x[:reference] - med), axis=0)
    z = (x - med) / np.maximum(scale, minimum_scale)
    y = (dates >= onset) & (dates <= end)
    assert not y[:calibration_end].any()
    return z, y, dates, cuts, onset


runs = {name: read_run(name) for name in names}
print({name: (len(r[0]), int(r[1].sum()), r[3]) for name, r in runs.items()}, flush=True)


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


def past_windows(z):
    padded = np.pad(z, ((window, 0), (0, 0)), mode='edge')
    return sliding_window_view(padded, window, axis=0)[:len(z)].transpose(0, 2, 1)


class GraphPredictor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(d, 8) * .25)
        self.encode = nn.Linear(window, 16)
        self.query = nn.Linear(24, 12)
        self.key = nn.Linear(24, 12)
        self.output = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x):
        v = self.encode(x.transpose(1, 2))
        e = nn.functional.normalize(self.embedding, dim=-1)
        index = (e @ e.T).topk(4, dim=-1).indices
        mask = torch.zeros_like(e @ e.T, dtype=torch.bool).scatter_(1, index, True)
        qk = torch.cat((v, self.embedding.expand(x.size(0), -1, -1)), dim=-1)
        a = self.query(qk) @ self.key(qk).transpose(-1, -2) / 12**.5
        a = (a + (e @ e.T)).masked_fill(~mask, -1e6).softmax(-1)
        return self.output(torch.cat((v, a @ v), dim=-1)).squeeze(-1)


class PatchViews(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.views = nn.ModuleList([nn.Linear(size*d, 32) for size in (4, 4)])
        self.q = nn.ModuleList([nn.Linear(32, 24) for _ in range(2)])
        self.k = nn.ModuleList([nn.Linear(32, 24) for _ in range(2)])

    def forward(self, x):
        patch = x.reshape(x.size(0), 4, 4, x.size(-1))
        inputs = [patch.flatten(2), patch.transpose(1, 2).flatten(2)]
        out = []
        for value, project, q, k in zip(inputs, self.views, self.q, self.k):
            h = torch.tanh(project(value))
            out.append((q(h) @ k(h).transpose(1, 2) / 24**.5).softmax(-1))
        # Lift attention from each view back to the same time-index grid.
        t = torch.arange(16)
        return out[0][:, t//4][:, :, t//4] / 4, out[1][:, t%4][:, :, t%4] / 4


def divergence(p, q):
    return ((p - q) * (p.clamp_min(1e-9).log() - q.clamp_min(1e-9).log())).sum(-1)


def train(model, x, loss, seed):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(25):
        for batches in torch.randperm(len(x), generator=generator).split(64):
            optimizer.zero_grad()
            value = loss(model, x[batches], batches)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()
    return model.eval()


def autoencoder(d):
    return nn.Sequential(nn.Linear(d, 24), nn.GELU(), nn.Linear(24, 4),
                         nn.GELU(), nn.Linear(4, 24), nn.GELU(), nn.Linear(24, d))


def robust_calibration(value, ref):
    center = np.median(ref)
    spread = 1.4826 * np.median(np.abs(ref-center))
    return (value-center) / max(spread, 1e-6)


def rms_score(a):
    return np.sqrt(np.mean(a**2, axis=-1))


def score_fold(held):
    train_names = [name for name in names if name != held]
    p = {name: past_windows(r[0]) for name, r in runs.items()}
    fit = np.concatenate([runs[name][0][slice(*runs[name][3][:2])] for name in train_names])
    fit_history = np.concatenate([p[name][slice(*runs[name][3][:2])] for name in train_names])
    # Winsorize the normalized training inputs to reduce early-outlier leverage.
    x, xh = tensor(fit.clip(-8, 8)), tensor(fit_history.clip(-8, 8))
    torch.manual_seed(42)
    time_ae = train(autoencoder(8), x[:, :8], lambda m,b,i: (m(b)-b).square().mean(), 42)
    freq_ae = train(autoencoder(14), x[:, 8:], lambda m,b,i: (m(b)-b).square().mean(), 42)
    graph = train(GraphPredictor(fit.shape[1]), xh,
                  lambda m,b,i: nn.functional.smooth_l1_loss(m(b), x[i]), 42)
    patch_fit = torch.cat((xh[:, 1:], x[:, None]), dim=1)
    def patch_loss(model, b, i):
        a, c = model(b)
        # Augmented views create a contrastive reference in this small proxy.
        perturbed = b.clone()
        perturbed[:, -4:] = perturbed[:, -4:] * 2.5 + .75
        a_bad, c_bad = model(perturbed)
        return divergence(a, c).mean() + torch.relu(.15 - divergence(a_bad,c_bad).mean(-1)).mean()
    patches = train(PatchViews(fit.shape[1]), patch_fit, patch_loss, 42)

    def score(name):
        z = runs[name][0]
        h = p[name]
        a = tensor(z)
        ah = tensor(h)
        with torch.no_grad():
            e_time = (time_ae(a[:, :8])-a[:, :8]).square().mean(-1).sqrt().numpy()
            e_freq = (freq_ae(a[:, 8:])-a[:, 8:]).square().mean(-1).sqrt().numpy()
            errors = np.concatenate([(graph(b)-target).abs().numpy()
                                     for b,target in zip(ah.split(256),a.split(256))])
            present = torch.cat((ah[:, 1:], a[:, None]), dim=1)
            contrast = torch.cat([divergence(*patches(b))[:, -4:].mean(-1)
                                  for b in present.split(256)]).numpy()
        hi = np.sqrt((np.maximum(z[:, :2], 0)**2).mean(-1))
        shape_hi = rms_score(z[:, 8:])
        short = np.concatenate((h[:, -3:], z[:, None]), axis=1).mean(1)
        context = h[:, :-3].mean(1)
        ctx_time = rms_score(short[:, :8] - context[:, :8])
        ctx_freq = rms_score(short[:, 8:] - context[:, 8:])
        return np.column_stack([hi, shape_hi, e_time, e_freq, ctx_time, ctx_freq, contrast]), errors

    raw = {name: score(name) for name in names}
    def calibration(key):
        return np.concatenate([raw[n][key][slice(*runs[n][3][1:])] for n in train_names])
    fit_err = calibration(1)
    graph_scale = np.maximum(np.quantile(fit_err,.75,axis=0)-np.quantile(fit_err,.25,axis=0), .05)
    graph_median = np.median(fit_err, axis=0)
    reference = calibration(0)
    def combine(name):
        raw_z, err = raw[name]
        norm = np.column_stack([robust_calibration(np.log1p(raw_z[:, k]), np.log1p(reference[:, k]))
                                for k in range(raw_z.shape[1])])
        h, b, t, f, ct, cf, d = norm.T
        g = np.max((err-graph_median)/graph_scale, axis=-1)
        g_ref = np.max((fit_err-graph_median)/graph_scale, axis=-1)
        g = robust_calibration(np.log1p(np.maximum(g,0)), np.log1p(np.maximum(g_ref,0)))
        dual, context = (t+f)/2, (ct+cf)/2
        return np.stack([h, b, dual, context, g, d, (h+b)/2, (h+dual)/2, (h+context)/2,
                         (h+g)/2, (h+d)/2], axis=-1)
    calibration_scores = np.concatenate([combine(n)[slice(*runs[n][3][1:])] for n in train_names])
    return combine(held), np.quantile(calibration_scores, .99, axis=0)


methods = ['RMS HI','Band HI','Dual-TF prototype','TFAD prototype','GDN prototype','DCdetector prototype',
           'RMS HI + Band HI','RMS HI + Dual-TF','RMS HI + TFAD','RMS HI + GDN','RMS HI + DCdetector']
results = []
for held in names:
    scores, thresholds = score_fold(held)
    _, labels, dates, cuts, onset = runs[held]
    start = cuts[-1]
    labels, dates = labels[start:], dates[start:]
    for i, method in enumerate(methods):
        s = scores[start:,i]
        over = s > thresholds[i]
        alarm = np.r_[False, False, (np.convolve(over.astype(int), np.ones(3, dtype=int), mode='valid')==3)]
        new_alarm = alarm & ~np.r_[False, alarm[:-1]]
        after = np.flatnonzero(alarm & labels)
        results.append(dict(bearing=held, method=method,
                            ap=average_precision_score(labels,s), auc=roc_auc_score(labels,s),
                            positives=int(labels.sum()), negatives=int((~labels).sum()),
                            pre_flagged=int((alarm & ~labels).sum()),
                            pre_alarm_events=int((new_alarm & ~labels).sum()),
                            delay_min=(dates[after[0]]-onset).total_seconds()/60 if len(after) else None,
                            detected=bool(len(after)),
                            first_alarm_relative_min=(dates[np.flatnonzero(new_alarm)[0]]-onset).total_seconds()/60 if new_alarm.any() else None))
    print('fold complete', held, flush=True)

data = pd.DataFrame(results)
data.to_csv(args.output/'pilot_by_bearing.csv', index=False)
summary = data.groupby('method', sort=False).agg(ap=('ap','mean'),auc=('auc','mean'),
        pre_flagged=('pre_flagged','sum'), negatives=('negatives','sum'),
        positives=('positives','sum'), pre_alarm_events=('pre_alarm_events','sum'),
        detected=('detected','sum'), median_delay_min=('delay_min','median')).reset_index()
summary['pre_flagged_rate'] = summary.pre_flagged / summary.negatives
summary['first_alarm_pre_bearings'] = data.assign(pre=data.first_alarm_relative_min<0).groupby('method',sort=False).pre.sum().values
summary.to_csv(args.output/'pilot_summary.csv', index=False)
print(summary.to_string(index=False), flush=True)

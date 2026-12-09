"""CPCS433 RF/MLP research. Offline URL parsing only; no website visits."""
import argparse, hashlib, ipaddress, json, platform, time, os
from pathlib import Path
from urllib.parse import urlsplit
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn, torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve, auc
# Repeat experiments with fixed random seeds.
SEEDS = [42, 123, 2026]
# Derived features to check for possible shortcuts.
RISK = ['URLSimilarityIndex', 'TLDLegitimateProb', 'URLCharProb', 'CharContinuationRate']
RF = {'n_estimators': 100, 'max_depth': 20, 'min_samples_leaf': 2, 'max_features': 'sqrt'}
MLP = {'width': 64, 'dropout': 0.2, 'lr': 0.001, 'batch': 512, 'weight_decay': 0.0001}
# Change one hyperparameter per trial.
RF_TRIALS = [
    ('trees', {'n_estimators': 200}),
    ('depth', {'max_depth': None}),
    ('leaf', {'min_samples_leaf': 1}),
    ('features', {'max_features': 0.5})]
MLP_TRIALS = [
    ('width', {'width': 128}),
    ('dropout', {'dropout': 0.0}),
    ('lr', {'lr': 0.0003}),
    ('batch', {'batch': 256}),
    ('regularization', {'weight_decay': 0.0})]

# Hash identifiers before saving results.
def sha(s):
    return hashlib.sha256(str(s).encode()).hexdigest()

def parse(s):
    try:
        p = urlsplit(s if '://' in s else '//' + s)
        return (p, (p.hostname or '').lower().rstrip('.'))
    except ValueError:
        return (None, '')

def ent(s):
    if not s:
        return 0.0
    p = np.array(list(Counter(s).values())) / len(s)
    return float(-(p * np.log2(p)).sum())

def is_ip(s):
    try:
        ipaddress.ip_address(s)
        return 1
    except ValueError:
        return 0

# Extract URL and hostname features without opening websites.
def lexical(s):
    p, h = parse(s)
    path = p.path if p else ''
    q = p.query if p else ''
    d = dict(
        https=int(bool(p and p.scheme.lower() == 'https')),
        scheme_present=int('://' in s),
        path_length=len(path),
        query_length=len(q),
        has_path=int(path not in ('', '/')),
        has_query=int(bool(q)),
        url_length=len(s),
        url_digits=sum((c.isdigit() for c in s)),
        url_special=sum((not c.isalnum() for c in s)),
        url_entropy=ent(s),
        url_letters_ratio=sum((c.isalpha() for c in s)) / max(1, len(s)))
    for name, c in [
        ('percent', '%'),
        ('at', '@'),
        ('slash', '/'),
        ('dot', '.'),
        ('hyphen', '-'),
        ('equals', '='),
        ('question', '?'),
        ('ampersand', '&')]:
        d['url_' + name] = s.count(c)
    d.update(
        host_length=len(h),
        host_digits=sum((c.isdigit() for c in h)),
        host_digit_ratio=sum((c.isdigit() for c in h)) / max(1, len(h)),
        host_dots=h.count('.'),
        host_hyphens=h.count('-'),
        host_entropy=ent(h),
        host_is_ip=is_ip(h),
        host_punycode=int('xn--' in h),
        host_max_label=max(map(len, h.split('.')), default=0),
        host_labels=len(h.split('.')))
    return d

# Load UCI data or synthetic data for code testing only.
def load(path, smoke):
    if smoke:
        rng = np.random.default_rng(55)
        n = 240
        y = rng.integers(0, 2, n)
        u = [f'https://site{i // 2}.example/{i}' for i in range(n)]
        return pd.DataFrame({
            'URL': u,
            'FILENAME': range(n),
            'URLLength': [len(x) for x in u],
            'URLSimilarityIndex': y * 100,
            'TLDLegitimateProb': y * 0.8 + 0.1,
            'URLCharProb': rng.random(n),
            'CharContinuationRate': rng.random(n),
            'LineOfCode': rng.integers(1, 100, n),
            'HasFavicon': rng.integers(0, 2, n),
            'label': y})
    if path:
        return pd.read_csv(path)
    from ucimlrepo import fetch_ucirepo
    return fetch_ucirepo(id=967).data.original.copy()

# Validate and clean the dataset.
def prepare(df, out, smoke):
    df = df.copy()
    df.columns = df.columns.str.strip()
    assert {'URL', 'label', 'LineOfCode', *RISK}.issubset(df.columns), list(df.columns)
    assert set(df.label.unique()) == {0, 1}
    if not smoke:
        assert len(df) == 235795, 'Expected original 235,795-row dataset'
        assert df.label.value_counts().to_dict() == {1: 134850, 0: 100945}, 'Unexpected class counts'
    audit = dict(
        raw_rows=len(df),
        raw_columns=len(df.columns),
        raw_label_counts=df.label.value_counts().to_dict(),
        missing=df.isna().sum().to_dict(),
        exact_duplicates=int(df.duplicated().sum()),
        synthetic=smoke)
    df = df[df.URL.notna()].copy()
    df.URL = df.URL.astype(str).str.strip()
    df['host'] = [parse(u)[1] for u in df.URL]
    df = df[df.host != ''].copy()

    # Normalize URL identity and ignore fragments.
    def key(s):
        p, h = parse(s)
        return p.scheme.lower() + '://' + p.netloc.lower() + p.path + ('?' + p.query if p.query else '') if p else s
    df['url_key'] = df.URL.map(key)
    c = df.groupby('url_key').label.nunique()
    c = c[c > 1].index
    audit['conflicting_rows_removed'] = int(df.url_key.isin(c).sum())
    df = df[~df.url_key.isin(c)].copy()
    audit['duplicate_url_rows_removed'] = int(df.url_key.duplicated().sum())
    df = df.drop_duplicates('url_key').reset_index(drop=True)
    # Group records by registrable domain.
    if smoke:
        groups = df.host.to_numpy()
    else:
        import tldextract
        ext = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

        def group(h):
            if is_ip(h):
                return h
            a = ext(h)
            return a.top_domain_under_public_suffix or h
        groups = np.array([group(h) for h in df.host])
    # Make phishing the positive class (1).
    y = 1 - df.label.to_numpy(int)
    ids = df.url_key.map(sha).to_numpy()
    excluded = {'filename', 'url', 'domain', 'tld', 'title', 'label', 'host', 'url_key'}
    cols = [c for c in df if c.lower() not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    assert set(RISK).issubset(cols)
    # Content columns start at LineOfCode in the original CSV.
    content = cols[cols.index('LineOfCode'):]
    official = df[cols].replace([np.inf, -np.inf], np.nan).astype('float32')
    raw = pd.DataFrame([lexical(u) for u in df.URL]).astype('float32')
    # Build the seven feature configurations.
    frames = {
        'E1_full': official,
        'E2_no_similarity': official.drop(columns=['URLSimilarityIndex']),
        'E3_no_derived': official.drop(columns=RISK),
        'E4_lexical': raw,
        'E5_host_only': raw[[c for c in raw if c.startswith('host_')]],
        'E6_content_only': official[content],
        'E7_format_only': raw[['https', 'scheme_present', 'has_path', 'has_query']]}
    audit.update(
        clean_rows=len(df),
        phishing=int(y.sum()),
        legitimate=int((y == 0).sum()),
        groups=len(set(groups)),
        features={k: list(v.columns) for k, v in frames.items()},
        excluded=[c for c in df if c not in cols])
    (out / 'audit.json').write_text(json.dumps(audit, indent=2, default=str))
    pd.crosstab(y, raw.https).to_csv(out / 'https_by_label.csv')
    return (frames, y, groups, ids)

# Create random or domain-separated train/validation/test splits.
def split(y, g, seed, mode):
    ix = np.arange(len(y))
    if mode == 'random':
        tr, r = train_test_split(ix, test_size=0.3, stratify=y, random_state=seed)
        va, te = train_test_split(r, test_size=0.5, stratify=y[r], random_state=seed + 1)
    else:

        # Select a group split close to the target size and class balance.
        def choose(ix, frac, rs):
            best = None
            for a, b in GroupShuffleSplit(n_splits=16, test_size=frac, random_state=rs).split(ix, y[ix], g[ix]):
                a, b = (ix[a], ix[b])
                if len(np.unique(y[a])) < 2 or len(np.unique(y[b])) < 2:
                    continue
                cost = abs(len(b) / len(ix) - frac) + abs(y[b].mean() - y[ix].mean()) + abs(y[a].mean() - y[ix].mean())
                if best is None or cost < best[0]:
                    best = (cost, a, b)
            if best is None:
                raise ValueError('No valid grouped split')
            return best[1:]
        tr, r = choose(ix, 0.3, seed)
        va, te = choose(r, 0.5, seed + 1)
        assert not (set(g[tr]) & set(g[va]) or set(g[tr]) & set(g[te]) or set(g[va]) & set(g[te]))
    assert len(set(tr) | set(va) | set(te)) == len(y) and len(tr) + len(va) + len(te) == len(y)
    assert all((len(np.unique(y[z])) == 2 for z in (tr, va, te)))
    return (tr, va, te)

# Train RF or MLP using the same data partitions.
def fit(model, params, X, y, tr, va, seed, smoke):
    start = time.perf_counter()
    # Fit imputation on training data only.
    imp = SimpleImputer(strategy='median', keep_empty_features=True)
    a = imp.fit_transform(X[tr])
    b = imp.transform(X[va])
    hist = []
    if model == 'RF':
        p = params.copy()
        p['n_estimators'] = 5 if smoke else p['n_estimators']
        m = RandomForestClassifier(**p, random_state=seed, n_jobs=2)
        m.fit(a, y[tr])
        pred = lambda z: m.predict_proba(imp.transform(z))[:, 1]
    else:
        # Scale MLP inputs using training statistics.
        sc = StandardScaler()
        a = sc.fit_transform(a)
        b = sc.transform(b)
        torch.manual_seed(seed)
        torch.set_num_threads(2)
        w = params['width']
        # Two hidden layers with ReLU and dropout.
        m = nn.Sequential(
            nn.Linear(a.shape[1], w),
            nn.ReLU(),
            nn.Dropout(params['dropout']),
            nn.Linear(w, w // 2),
            nn.ReLU(),
            nn.Dropout(params['dropout']),
            nn.Linear(w // 2, 1))
        opt = torch.optim.Adam(m.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
        loss = nn.BCEWithLogitsLoss()
        ta = torch.tensor(a, dtype=torch.float32)
        ya = torch.tensor(y[tr], dtype=torch.float32)
        tb = torch.tensor(b, dtype=torch.float32)
        yb = torch.tensor(y[va], dtype=torch.float32)
        gen = torch.Generator().manual_seed(seed)
        best = float('inf')
        stale = 0
        # Train in batches and monitor validation loss.
        for epoch in range(2 if smoke else 40):
            m.train()
            total = 0.0
            for idx in torch.randperm(len(ta), generator=gen).split(params['batch']):
                opt.zero_grad()
                l = loss(m(ta[idx]).flatten(), ya[idx])
                l.backward()
                opt.step()
                total += l.item() * len(idx)
            m.eval()
            with torch.no_grad():
                vl = loss(m(tb).flatten(), yb).item()
            hist.append(dict(epoch=epoch + 1, train_loss=total / len(ta), val_loss=vl))
            # Save the best weights and stop if loss stops improving.
            if vl < best - 1e-05:
                best = vl
                state = {k: v.detach().clone() for k, v in m.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 5:
                break
        m.load_state_dict(state)
        m.eval()

        def pred(z):
            t = torch.tensor(sc.transform(imp.transform(z)), dtype=torch.float32)
            with torch.no_grad():
                return torch.cat([torch.sigmoid(m(x).flatten()) for x in t.split(8192)]).numpy()
    return (pred, time.perf_counter() - start, hist)

# Calculate classification scores and confusion matrix counts.
def metrics(y, p, t):
    h = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
    pr, rc, _ = precision_recall_curve(y, p)
    return dict(
        accuracy=accuracy_score(y, h),
        precision=precision_score(y, h, zero_division=0),
        recall=recall_score(y, h),
        f1=f1_score(y, h, zero_division=0),
        roc_auc=roc_auc_score(y, p),
        pr_auc=auc(rc, pr),
        average_precision=average_precision_score(y, p),
        fpr=fp / (fp + tn),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp))

# Maximize validation recall at a false-positive rate of at most 1%.
def threshold(y, p):
    f, r, t = roc_curve(y, p, drop_intermediate=False)
    ok = np.flatnonzero(f <= 0.01)
    return float(t[ok[np.argmax(r[ok])]])

# Run the experiments and export results.
def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [42] if args.smoke else args.seeds
    import importlib.metadata as md
    (out / 'environment.json').write_text(json.dumps(dict(
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
        device='CPU',
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        torch=torch.__version__,
        tldextract=md.version('tldextract') if not args.smoke else 'not used',
        synthetic=args.smoke), indent=2))
    frames, y, g, ids = prepare(load(args.csv, args.smoke), out, args.smoke)
    results = []
    tuning = []
    curves = []
    manifests = []
    errors = []
    imps = []
    preds = []
    for seed in seeds:
        for mode in ['random', 'domain_grouped']:
            tr, va, te = split(y, g, seed, mode)
            for name, ix in [('train', tr), ('validation', va), ('test', te)]:
                manifests.append(pd.DataFrame(dict(
                    seed=seed,
                    split=mode,
                    partition=name,
                    id=ids[ix],
                    group_hash=[sha(x) for x in g[ix]],
                    phishing=y[ix])))
            for model, base, trials in [('RF', RF, RF_TRIALS), ('MLP', MLP, MLP_TRIALS)]:
                X = frames['E4_lexical'].to_numpy()
                best = (-1, None)
                # Tune on validation average precision only.
                for name, change in [('baseline', {}), *trials]:
                    params = {**base, **change}
                    pred, sec, _ = fit(model, params, X, y, tr, va, seed, args.smoke)
                    ap = average_precision_score(y[va], pred(X[va]))
                    tuning.append(dict(
                        seed=seed,
                        split=mode,
                        model=model,
                        variant=name,
                        params=json.dumps(params),
                        validation_ap=ap,
                        fit_seconds=sec))
                    if ap > best[0]:
                        best = (ap, params)
                # Keep baseline settings fixed for ablations; tune E8 separately.
                for exp, frame in {**frames, 'E8_lexical_tuned': frames['E4_lexical']}.items():
                    params = best[1] if exp == 'E8_lexical_tuned' else base
                    X = frame.to_numpy()
                    pred, sec, h = fit(model, params, X, y, tr, va, seed, args.smoke)
                    pv = pred(X[va])
                    start = time.perf_counter()
                    pt = pred(X[te])
                    elapsed = time.perf_counter() - start
                    # Evaluate fixed and validation-selected thresholds.
                    for policy, t in [('fixed_0.5', 0.5), ('validation_fpr_1pct', threshold(y[va], pv))]:
                        results.append(dict(
                            seed=seed,
                            split=mode,
                            model=model,
                            experiment=exp,
                            policy=policy,
                            n_features=X.shape[1],
                            train_n=len(tr),
                            val_n=len(va),
                            test_n=len(te),
                            threshold=t,
                            validation_fpr=metrics(y[va], pv, t)['fpr'],
                            fit_seconds=sec,
                            inference_us_per_row=elapsed * 1000000.0 / len(te),
                            params=json.dumps(params),
                            **metrics(y[te], pt, t)))
                    for row in h:
                        curves.append(dict(seed=seed, split=mode, model=model, experiment=exp, **row))
                    # Save errors and paired model predictions for E4.
                    if exp == 'E4_lexical' and seed == seeds[0]:
                        z = pd.DataFrame(dict(
                            seed=seed,
                            split=mode,
                            model=model,
                            id=ids[te],
                            actual=y[te],
                            probability=pt,
                            prediction=(pt >= 0.5).astype(int)))
                        preds.append(z)
                        errors.append(z.join(frame.iloc[te].reset_index(drop=True)).query('actual != prediction'))
                    # Shuffle features to estimate validation importance.
                    if exp in ['E1_full', 'E4_lexical'] and seed == seeds[0]:
                        rng = np.random.default_rng(seed)
                        ix = rng.choice(va, size=min(5000, len(va)), replace=False)
                        score = average_precision_score(y[ix], pred(X[ix]))
                        for j, c in enumerate(frame):
                            drops = []
                            for _ in range(2):
                                a = X[ix].copy()
                                a[:, j] = rng.permutation(a[:, j])
                                drops.append(score - average_precision_score(y[ix], pred(a)))
                            imps.append(dict(
                                seed=seed,
                                split=mode,
                                model=model,
                                experiment=exp,
                                feature=c,
                                validation_ap_drop=np.mean(drops)))
                    print(seed, mode, model, exp, flush=True)
    # Export metrics, tuning, learning curves, and split records.
    r = pd.DataFrame(results)
    r.to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(tuning).to_csv(out / 'hyperparameter_trials.csv', index=False)
    pd.DataFrame(curves).to_csv(out / 'learning_curves.csv', index=False)
    pd.concat(manifests).to_csv(out / 'split_manifest.csv.gz', index=False, compression='gzip')
    pd.concat(errors).to_csv(out / 'errors.csv', index=False)
    pd.DataFrame(imps).to_csv(out / 'permutation_importance.csv', index=False)
    p = pd.concat(preds).pivot(index=['seed', 'split', 'id', 'actual'], columns='model', values=['prediction', 'probability']).reset_index()
    p.columns = ['_'.join((str(x) for x in c if x != '')) for c in p.columns]
    p['both_wrong'] = (p.prediction_RF != p.actual) & (p.prediction_MLP != p.actual)
    p.to_csv(out / 'paired_predictions.csv', index=False)
    # Summarize repeated runs with mean and standard deviation.
    ms = [
        'accuracy',
        'precision',
        'recall',
        'f1',
        'roc_auc',
        'pr_auc',
        'average_precision',
        'fpr',
        'fit_seconds',
        'inference_us_per_row']
    s = r.groupby(['split', 'model', 'experiment', 'policy'])[ms].agg(['mean', 'std'])
    s.columns = ['_'.join(c) for c in s.columns]
    s.to_csv(out / 'summary.csv')
    # Calculate paired changes between feature configurations.
    p = r.pivot(index=['seed', 'split', 'model', 'policy'], columns='experiment', values=ms[:8])
    contrasts = []
    for a, b in [
        ('E1_full', 'E2_no_similarity'),
        ('E2_no_similarity', 'E3_no_derived'),
        ('E4_lexical', 'E5_host_only'),
        ('E4_lexical', 'E8_lexical_tuned')]:
        for m in ms[:8]:
            for k, v in (p[m][b] - p[m][a]).items():
                contrasts.append(dict(
                    zip(['seed', 'split', 'model', 'policy'], k),
                    contrast=b + ' minus ' + a,
                    metric=m,
                    delta=v))
    pd.DataFrame(contrasts).to_csv(out / 'ablation_deltas.csv', index=False)
    # Plot model comparisons, confusion matrices, and diagnostics.
    for m, policy in [
        ('f1', 'fixed_0.5'),
        ('roc_auc', 'fixed_0.5'),
        ('recall', 'validation_fpr_1pct'),
        ('fpr', 'validation_fpr_1pct')]:
        a = r[r.policy == policy].pivot_table(index='experiment', columns=['split', 'model'], values=m)
        ax = a.plot.bar(figsize=(11, 5))
        ax.set_ylabel(m)
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out / f'{m}_comparison.png', dpi=180)
        plt.close()
    for _, x in r[(r.seed == seeds[0]) & (r.experiment == 'E4_lexical') & (r.policy == 'fixed_0.5')].iterrows():
        a = np.array([[x.tn, x.fp], [x.fn, x.tp]], int)
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(a, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(a[i, j]),
                    ha='center',
                    va='center',
                    color='white' if a[i, j] > a.max() / 2 else 'black')
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=['Legit', 'Phish'],
            yticklabels=['Legit', 'Phish'],
            xlabel='Predicted',
            ylabel='Actual',
            title=f'{x.model} / {x.split} / E4')
        fig.tight_layout()
        fig.savefig(out / f'cm_{x.model}_{x.split}.png', dpi=180)
        plt.close(fig)
    for (mode, model, exp), a in pd.DataFrame(imps).groupby(['split', 'model', 'experiment']):
        a.nlargest(10, 'validation_ap_drop').sort_values('validation_ap_drop').plot.barh(x='feature', y='validation_ap_drop', legend=False, figsize=(7, 4))
        plt.xlabel('Validation average precision drop')
        plt.tight_layout()
        plt.savefig(out / f'importance_{mode}_{model}_{exp}.png', dpi=180)
        plt.close()
    for (mode, exp), a in pd.DataFrame(curves).query('seed == @seeds[0]').groupby(['split', 'experiment']):
        a.plot(x='epoch', y=['train_loss', 'val_loss'], figsize=(6, 4))
        plt.ylabel('Binary cross-entropy')
        plt.tight_layout()
        plt.savefig(out / f'learning_{mode}_{exp}.png', dpi=150)
        plt.close()
    print('Completed', len(r), 'metric rows. SYNTHETIC ONLY' if args.smoke else 'REAL DATA RUN')

def cli():
    p = argparse.ArgumentParser()
    p.add_argument('--csv')
    p.add_argument('--out', default='results')
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--smoke', action='store_true')
    main(p.parse_args())
if __name__ == '__main__':
    cli()

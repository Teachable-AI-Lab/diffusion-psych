"""Simulate the participants of one classic design with one learner (procedures in dpsych/procedures.py).

  --learner diffusion        developed diffusion model (dpsych env, GPU)
  --learner cobweb_photo|gcm|prototype   comparison learners on the same photographs (cobweb env, CPU)
One JSON per participant in results/<design>/<learner>_<tag>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, designs, procedures  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--design", required=True)
p.add_argument("--learner", default="diffusion")
p.add_argument("--ckpt", default="/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt")
p.add_argument("--tag", default="default")
p.add_argument("--subjects", default="", help="python slice of participant ids, e.g. 0:8; default all")
p.add_argument("--n_test_photos", type=int, default=32)
p.add_argument("--condition", default="varied", choices=["varied", "canonical"])
p.add_argument("--max_runs", type=int, default=0, help="override design max runs/blocks (pilots)")
# diffusion learner
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--optim", default="adam_reset")
p.add_argument("--n_noise", type=int, default=16)
p.add_argument("--k", type=int, default=4)
p.add_argument("--params", default="all")
p.add_argument("--n_sigma", type=int, default=24)
p.add_argument("--n_eps", type=int, default=1)
p.add_argument("--train_n_sigma", type=int, default=12, help="cheaper estimate for responses during training")
# baselines
# modes learner (labels attached to the developed model's own prototypes; dpsych/modes.py)
p.add_argument("--n_levels", type=int, default=12)
p.add_argument("--smin", type=float, default=0.05)
p.add_argument("--smax", type=float, default=10.0)
p.add_argument("--n_draws", type=int, default=1)
p.add_argument("--sigma_p", type=float, default=0.2, help="perceptual (glimpse) noise; registry R8")
p.add_argument("--alpha_labels", type=float, default=1.0, help="Laplace smoothing of label counts; registry R10")
p.add_argument("--band", default="", help="lo:hi noise band for band-limited readout")
p.add_argument("--backoff", action="store_true", help="R15b: hierarchical backoff smoothing (basins learner)")
p.add_argument("--sigma_m", type=float, default=0.0, help="R15c: memory-encoding noise; > 0 selects the noisy-trace basin learner")
p.add_argument("--cobweb", action="store_true", help="R16: Cobweb predict (best-first, p(x|c)-weighted) over basins")
p.add_argument("--max_nodes", type=int, default=100, help="R16: Cobweb max_nodes")
p.add_argument("--dedupe", action="store_true", help="R16b: one attribute per distinct non-trivial partition")
p.add_argument("--mass", action="store_true", help="R16c: mass-weighted read-out over the extracted basin hierarchy")
p.add_argument("--ablate", default="", help="R18 ablations: noprior,nomass,nolabel")
p.add_argument("--split_sigma", type=float, default=0.0, help="R19d: per-band tokens, fine below this sigma (0 = off)")
p.add_argument("--fine_ratio", type=float, default=1.0, help="R19d: fine-token update as a fraction of the Adam step")
p.add_argument("--readout", default="elbo", choices=["elbo", "reliability"], help="R19c: reliability-weighted band vote")
p.add_argument("--glimpse", type=float, default=0.0, help="R19b: study exposures are glimpses x + sigma eps (diffusion learner)")
p.add_argument("--feat", default="oracle", choices=["oracle", "bottleneck", "pixel"], help="R18: gausscobweb features")
p.add_argument("--feature", default="pixel", choices=["pixel", "bottleneck"], help="R12: bottleneck")
p.add_argument("--bandwidth", default="mmse", choices=["mmse", "spread"], help="R12: spread (glimpse spread)")
p.add_argument("--res", type=int, default=16)
p.add_argument("--spec", type=float, default=20.0)
p.add_argument("--alpha", type=float, default=0.01)
args = p.parse_args()

design = designs.DESIGNS[args.design]()
out_dir = f"/coc/flash10/ksingara3/diffusion-psych/results/{args.design}/{args.learner}_{args.condition}_{args.tag}"
os.makedirs(out_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(out_dir, "args.json"), "w"), indent=1)
imgs = data.images(mmap=True)
labels = list(design.labels)

if args.learner == "diffusion":
    import torch

    from dpsych import edm
    from dpsych.learner import DiffusionLearner, band_loglik, build, load_developed

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        print("WARNING: running on CPU", flush=True)
    developed = load_developed(args.ckpt, dev)
    print(f"developed model step {developed['step']}", flush=True)
    grids = {"train": edm.sigma_grid(args.train_n_sigma), "test": edm.sigma_grid(args.n_sigma)}
    reference = build(developed, dev).requires_grad_(False)

    class Adapter:
        def __init__(self, s):
            self.L = DiffusionLearner(developed, labels, dev, lr=args.lr, k_steps=args.k, params=args.params,
                                      n_sigma=args.n_sigma, n_eps=args.n_eps, seed=s, optim=args.optim,
                                      n_noise=args.n_noise, reference=reference, split_sigma=args.split_sigma or None,
                                      fine_ratio=args.fine_ratio)
            self.rng = np.random.default_rng(40013 + s)  # self-labelling draws (no-feedback trials)

        def classify(self, photos, phase):
            self.L.sigmas = grids[phase]
            return self.L.classify(data.to_tensor_batch(photos)).cpu().numpy()

        def study(self, photo, label):
            if label is None:  # no feedback (HC84): the network labels the photo itself by sampling its own posterior
                # and trains that token (bug fix 2026-12-05: before, only the lab-context token trained, so category
                # tokens never moved and no-feedback cells were chance; as GaussCobwebLearner.study)
                p = np.asarray(self.classify(photo, "train"))[0].astype(np.float64)
                label = labels[int(self.rng.choice(len(p), p=p / p.sum()))]
            self.L.study(data.to_tensor_batch(photo), label, glimpse=args.glimpse)

        def recognize(self, photos):
            self.L.sigmas = grids["test"]
            return self.L.recognize(data.to_tensor_batch(photos)).cpu().numpy()

    BANDS = ((0.01, 0.1), (0.1, 1.0), (1.0, 20.0))  # R19c: low (exemplar) / mid / high (prototype) noise bands

    class ReliabilityAdapter(Adapter):
        """R19c read-out: each noise band votes with its own class answer; votes are combined by the Bayes-optimal rule
        for independent classifiers of known accuracy (weight = log r_b / (1 - r_b)), r_b = (correct_b + 1) / (n_b + 2) =
        the band's running accuracy on this participant's own training trials (feedback). Early, bands with little track
        record carry little weight; a band earns weight as it proves reliable."""

        def __init__(self, s):
            super().__init__(s)
            self.correct = np.zeros(len(BANDS)); self.n = np.zeros(len(BANDS)); self.last_votes = None

        def classify(self, photos, phase):
            self.L.sigmas = grids[phase]
            ll = band_loglik(self.L, data.to_tensor_batch(photos), BANDS).cpu().numpy()  # (nb, L, B)
            votes = ll.argmax(1)  # (nb, B)
            r = (self.correct + 1) / (self.n + 2)
            w = np.log(r / (1 - r))
            s = np.zeros((votes.shape[1], len(labels)))
            for b in range(len(BANDS)):
                s[np.arange(votes.shape[1]), votes[b]] += w[b]
            p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            if phase == "train":
                self.last_votes = votes[:, 0]
            return p

        def study(self, photo, label):
            if label is not None and self.last_votes is not None:
                self.correct += (self.last_votes == labels.index(label)); self.n += 1
            self.last_votes = None
            super().study(photo, label)

    if args.readout == "reliability":
        make = ReliabilityAdapter
    else:
        make = Adapter
elif args.learner == "modes":
    import torch

    from dpsych import modes
    from dpsych.learner import build, load_developed

    dev = torch.device("cuda")
    developed = load_developed(args.ckpt, dev)
    print(f"developed model step {developed['step']}", flush=True)
    model = build(developed, dev).requires_grad_(False)
    sig = modes.level_grid(args.n_levels, args.smin, args.smax)
    dev_idx = np.sort(np.random.default_rng(7).choice(np.flatnonzero(~data.holdout_mask()), 64, replace=False))
    if args.bandwidth == "spread":  # registry R12
        var = modes.glimpse_spread(model, data.to_tensor_batch(imgs[dev_idx]), args.sigma_p, sig, args.feature)
    else:
        var = modes.posterior_variance(model, data.to_tensor_batch(imgs[dev_idx]), sig)
    print("levels", [round(s, 3) for s in sig.tolist()], "\nposterior var", [f"{v:.2e}" for v in var.tolist()],
          flush=True)
    band = tuple(float(b) for b in args.band.split(":")) if args.band else None
    ref_idx = np.sort(np.random.default_rng(8).choice(np.flatnonzero(~data.holdout_mask()), 512, replace=False))
    ref = modes.reference_prototypes(model, data.to_tensor_batch(imgs[ref_idx]), args.sigma_p, sig, feature=args.feature)
    make = lambda s: modes.ModeLearner(model, labels, sig, var, sigma_p=args.sigma_p, n_draws=args.n_draws,  # noqa: E731
                                       band=band, seed=s, ref=ref, alpha=args.alpha_labels, feature=args.feature)
elif args.learner == "basins":  # registry R15: mode-basin concepts (dccg ascent), Cobweb-style pooled labels
    import torch

    from dpsych import basins
    from dpsych.learner import build, load_developed
    from dpsych.zw_adapters import EdmEps

    dev = torch.device("cuda")
    developed = load_developed(args.ckpt, dev)
    print(f"developed model step {developed['step']}", flush=True)
    meps = EdmEps(build(developed, dev).eval().requires_grad_(False)).to(dev).eval()
    refp = f"/coc/flash10/ksingara3/diffusion-psych/results/r15_ref_modes_step{developed['step']}.pt"
    if os.path.exists(refp):
        ref = torch.load(refp, map_location=dev)
    else:
        ref_idx = np.sort(np.random.default_rng(8).choice(np.flatnonzero(~data.holdout_mask()), 512, replace=False))
        ref = basins.reference_modes(meps, data.to_tensor_batch(imgs[ref_idx]).to(dev))
        torch.save(ref.cpu(), refp + ".tmp"); os.replace(refp + ".tmp", refp)
    if args.cobweb:  # R16: Cobweb predict ported onto the basin hierarchy
        make = lambda s: basins.CobwebBasinLearner(meps, labels, ref, alpha=args.alpha_labels, max_nodes=args.max_nodes, seed=s, dedupe=args.dedupe, mass=args.mass)  # noqa: E731
    elif args.sigma_m > 0:  # R15c
        make = lambda s: basins.NoisyTraceBasinLearner(meps, labels, ref, args.sigma_m, alpha=args.alpha_labels, seed=s)  # noqa: E731
    else:
        make = lambda s: basins.BasinLearner(meps, labels, ref, alpha=args.alpha_labels, seed=s, backoff=args.backoff)  # noqa: E731
elif args.learner == "gausscobweb":  # registry R18 step 2: count-smoothed attributes, scale-space concepts, mass read-out
    from dpsych.gausslearner import GaussCobwebLearner

    if args.feat == "oracle":
        make = lambda s: GaussCobwebLearner(labels, alpha=args.alpha_labels, mode="oracle", max_nodes=args.max_nodes, seed=s, ablate=args.ablate)  # noqa: E731
    else:
        import torch

        from dpsych.learner import build, load_developed

        dev = torch.device("cuda")
        developed = load_developed(args.ckpt, dev)
        print(f"developed model step {developed['step']}", flush=True)
        edm = build(developed, dev).eval().requires_grad_(False)
        ref_idx = np.sort(np.random.default_rng(8).choice(np.flatnonzero(~data.holdout_mask()), 512, replace=False))
        base = GaussCobwebLearner(labels, alpha=args.alpha_labels, mode=args.feat, edm=edm, ref_photos=np.asarray(imgs[ref_idx]))
        make = lambda s: GaussCobwebLearner(labels, alpha=args.alpha_labels, mode=args.feat, edm=edm, max_nodes=args.max_nodes,  # noqa: E731
                                            seed=s, basis=(base.mu, base.U), ablate=args.ablate)
else:
    from dpsych.baselines import BASELINES

    make = lambda s: BASELINES[args.learner](labels, res=args.res, spec=args.spec, alpha=args.alpha)  # noqa: E731

subj_ids = list(range(design.n_subjects))
if args.subjects:
    a, b = (int(v) for v in args.subjects.split(":"))
    subj_ids = subj_ids[a:b]
for s in subj_ids:
    f_out = os.path.join(out_dir, f"subj_{s:03d}.json")
    if os.path.exists(f_out):
        continue
    t0 = time.time()
    rec = procedures.run_subject(design, make(s), s, imgs, condition=args.condition,
                                 n_test_photos=args.n_test_photos, max_runs=args.max_runs)
    rec["seconds"] = time.time() - t0
    rec["learner"] = args.learner
    json.dump(rec, open(f_out + ".tmp", "w"))
    os.replace(f_out + ".tmp", f_out)
    cor = [t["correct"] for t in rec["trials"] if t["correct"] is not None]  # None = no-feedback arm (hc84)
    acc = np.mean(cor) if cor else float("nan")
    print(f"subject {s} done in {rec['seconds']:.0f}s, training accuracy {acc:.3f}", flush=True)

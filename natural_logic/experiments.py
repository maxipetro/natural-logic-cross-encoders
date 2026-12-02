"""The experiment list: every build and every run the paper reports.

    python -m natural_logic.experiments                 # every run id
    python -m natural_logic.experiments --builds        # the builds, in the order they are made
    python -m natural_logic.experiments --show <run id> # one run's settings

A run id reads <architecture>/<treatment>/<policy>/s<seed>, e.g.
dual-head/set0.3/drop/s13. The treatments:

    forced    the forced label of every pair (the crowd's three-way verdict mapped to
              one relation), cross-entropy; no policy, since no LLM answer is used
    llm       the LLM label, cross-entropy
    set<λ>    the label set and the LLM label, set loss + λ times the cross-entropy
    set       primitive-only-bce only: the primitive loss on the bits the set fixes

The policy says what happens to a pair whose LLM answer lies outside the human set
(replace, crowd or drop; natural_logic.data.label_policy). The philosophy runs finetune the
released model (dual-head/set0.3/drop) on the philosophy corpus.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

from .data.label_policy import Reading, reading

SEEDS = (13, 42, 7)
LAMBDAS = (0, 0.1, 0.3, 1, 3)
POLICIES = ("replace", "crowd", "drop")
# the four models of the architecture x treatment comparison
GRID = ("dual-head", "single-head-linear", "primitive-only")      # + primitive-only-bce
# further models, one run each at the main setting (Set_0.3, drop)
OTHERS = ("single-head", "dual-head-linear", "hierarchical", "bi-encoder")
RELEASED = "dual-head/set0.3/drop/s13"

# The steps that make the data, in order (natural_logic.data.*)
BUILDS = {
    "natural pairs": "python -m natural_logic.data.natural collect && python -m natural_logic.data.natural merge",
    "natural": "python -m natural_logic.data.build",
    "synthetic": "python -m natural_logic.data.synthetic",
    "corpus": "python -m natural_logic.data.mix corpus",
    "philosophy, terms": "python -m natural_logic.data.philosophy",
    "philosophy-replay": "python -m natural_logic.data.mix philosophy-replay",
    "test sets": "python -m natural_logic.evaluate.testsets",
}


@dataclass(frozen=True)
class Run:
    id: str
    arch: str
    treatment: str            # forced / llm / set<λ> / set
    policy: Optional[str]     # replace / crowd / drop; None for forced
    seed: int
    build: str = "corpus"
    label_weight: float = 0.0
    epochs: int = 3
    lr: float = 1e-5
    head_lr_factor: float = 3.0
    init_from: Optional[str] = None

    def reading(self) -> Reading:
        if self.treatment == "forced":
            return reading("crowd", forced=True)
        return reading(self.policy)

    def hard_labels(self) -> bool:
        return self.treatment in ("forced", "llm")


def _run(arch: str, treatment: str, policy: Optional[str], seed: int, **kw) -> Run:
    parts = [arch, treatment] + ([policy] if policy else []) + [f"s{seed}"]
    weight = float(treatment[3:]) if treatment.startswith("set") and treatment != "set" else 0.0
    return Run("/".join(parts), arch, treatment, policy, seed, label_weight=weight, **kw)


def runs() -> list[Run]:
    """Seed 13: every treatment under every policy for the four models of the
    comparison, the further models once, the frozen probe on forced labels. Seeds 42
    and 7 repeat Forced, and LLM, Set_0 and Set_0.3 under drop, for the four models.
    Every seed: the philosophy finetune of the released model."""
    out = []
    for seed in SEEDS:
        full = seed == SEEDS[0]
        for arch in GRID:
            out.append(_run(arch, "forced", None, seed))
            if full:
                for policy in POLICIES:
                    out.append(_run(arch, "llm", policy, seed))
                    out += [_run(arch, f"set{lam:g}", policy, seed) for lam in LAMBDAS]
            else:
                out += [_run(arch, t, "drop", seed) for t in ("llm", "set0", "set0.3")]
        out.append(_run("primitive-only-bce", "forced", None, seed))
        for policy in (POLICIES if full else ("drop",)):
            out += [_run("primitive-only-bce", t, policy, seed) for t in ("llm", "set")]
        if full:
            out += [_run(arch, "set0.3", "drop", seed) for arch in OTHERS]
            # the frozen probe collapses under label sets, so it trains on forced labels
            out.append(_run("frozen-probe", "forced", None, seed))
        out.append(Run(f"philosophy/dual-head/s{seed}", "dual-head", "set0.3", "drop", seed,
                       build="philosophy-replay", label_weight=0.3, lr=5e-6,
                       head_lr_factor=1.0, init_from=f"dual-head/set0.3/drop/s{seed}"))
    return out


def run(run_id: str) -> Run:
    for r in runs():
        if r.id == run_id:
            return r
    raise KeyError(f"no run {run_id!r} (python -m natural_logic.experiments lists them)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--builds", action="store_true")
    ap.add_argument("--show", metavar="RUN")
    args = ap.parse_args()
    if args.builds:
        for name, how in BUILDS.items():
            print(f"{name:<20} {how}")
    elif args.show:
        print(run(args.show))
    else:
        for r in runs():
            print(r.id)


if __name__ == "__main__":
    main()

"""Upload the release (release/export.py OUT) to Hugging Face. Needs `hf auth login` with
a write token.

    python release/upload.py upload OUT [NAME ...]   # create the repositories (private) and upload
    python release/upload.py check                   # load every model from the hub and classify
    python release/upload.py cards                   # upload release/cards/*.md as the README.md files
    python release/upload.py publish                 # make every repository public
    python release/upload.py status

Everything is uploaded private; publish is a separate step, done when the GitHub
repository goes public.
"""
from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

api = HfApi()


def repos():
    """(repo id, repo type, folder in OUT) of every repository."""
    for name in C.MODELS:
        yield C.model_id(name), "model", Path("models") / name
    for name in C.DATASETS:
        yield C.model_id(name), "dataset", Path("datasets") / name


def upload(out: Path, only: list[str]) -> None:
    for rid, kind, folder in repos():
        if only and rid.split("/")[1] not in only:
            continue
        if not (out / folder / "README.md").exists():
            raise SystemExit(f"{out / folder}: not exported")
        api.create_repo(rid, repo_type=kind, private=True, exist_ok=True)
        api.upload_large_folder(repo_id=rid, repo_type=kind, folder_path=str(out / folder),
                                private=True)
        print("uploaded", kind, rid, flush=True)


def cards() -> None:
    for rid, kind, _ in repos():
        card = HERE / "cards" / f"{rid.split('/')[1]}.md"
        api.upload_file(repo_id=rid, repo_type=kind, path_or_fileobj=str(card),
                        path_in_repo="README.md", commit_message="Card")
        print("card", rid, flush=True)


def check() -> None:
    """Every model and seed from the hub, on pairs whose relation is clear."""
    from natural_logic.classify import Classifier
    pairs = [("A man is sitting.", "A man is not sitting.", "negation"),
             ("A dog is running.", "An animal is running.", "forward"),
             ("An animal is running.", "A dog is running.", "reverse"),
             ("A man is playing a guitar.", "A guitar is being played by a man.", "equivalence"),
             ("A cat is sleeping on the sofa.", "A dog is sleeping on the sofa.", "alternation")]
    a, b, gold = zip(*pairs)
    for name in C.MODELS:
        for folder in [""] + [f"/seed{s}" for s in C.SEEDS]:
            mid = C.model_id(name) + folder
            got = [r["relation"] for r in Classifier(mid)(list(a), list(b))]
            print(f"{mid}: {sum(g == x for g, x in zip(gold, got))}/{len(gold)}",
                  "" if got == list(gold) else f"(got {got})", flush=True)


def publish() -> None:
    for rid, kind, _ in repos():
        api.update_repo_settings(rid, repo_type=kind, private=False)
        print("public", kind, rid, flush=True)


def status() -> None:
    for rid, kind, _ in repos():
        if not api.repo_exists(rid, repo_type=kind):
            print("missing", kind, rid)
            continue
        info = api.repo_info(rid, repo_type=kind, files_metadata=True)
        size = sum(f.size or 0 for f in info.siblings) / 1e9
        print(f"{'private' if info.private else 'public '} {kind:7} {rid}: "
              f"{len(info.siblings)} files, {size:.1f} GB")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "upload":
        upload(Path(sys.argv[2]), sys.argv[3:])
    elif action == "cards":
        cards()
    elif action == "check":
        check()
    elif action == "publish":
        publish()
    elif action == "status":
        status()
    else:
        raise SystemExit(__doc__)

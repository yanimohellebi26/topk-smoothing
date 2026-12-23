"""Vérifie les options --losses et --eps de run_exp3_cifar_noise.py, sans données ni entraînement."""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_exp3_cifar_noise as exp3


def _lancer(*options):
    appels = []

    def faux_entrainement(**kw):
        appels.append((kw["extra_meta"], kw["loss_fn"], Path(kw["save_json_path"]).name))
        scores = {"micro_top5": 80.0, "micro_top1": 50.0}
        return {"test_metrics": scores, "best_val_metrics": scores}

    with (
        mock.patch.object(exp3, "train_and_evaluate", faux_entrainement),
        mock.patch.object(exp3, "load_cifar100_balanced", lambda **kw: {"actual_noise_rate": kw["noise_prob"]}),
        mock.patch.object(exp3, "build_model", lambda *a, **k: None),
        mock.patch.object(sys, "argv", ["run_exp3", *options]),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        exp3.main()
    return appels


def test_eps1_seul():
    with tempfile.TemporaryDirectory() as d:
        appels = _lancer("--losses", "noised_bal", "--eps", "1.0", "--seeds", "0", "1", "2", "--out-dir", d)
        assert len(appels) == 9
        assert all(perte.eps == 1.0 and meta["eps"] == 1.0 for meta, perte, _ in appels)
        assert len({nom for *_, nom in appels}) == 9
        resume = json.loads((Path(d) / "exp3_noise_summary.json").read_text(encoding="utf-8"))
        assert list(resume["results"]["p04"]["methods"]) == ["noised_bal"]


def test_defaut_inchange():
    with tempfile.TemporaryDirectory() as d:
        appels = _lancer("--out-dir", d)
        assert len(appels) == 18
        assert {perte.eps for meta, perte, _ in appels if meta["loss"] == "noised_bal"} == {0.2}


def test_refuse_d_ecraser_les_resultats():
    for options in (["--eps", "1.0"], ["--losses", "ce"]):
        try:
            _lancer(*options)
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError("aurait dû demander un autre --out-dir")


if __name__ == "__main__":
    test_eps1_seul()
    test_defaut_inchange()
    test_refuse_d_ecraser_les_resultats()
    print("[OK] options --losses et --eps de l'expérience 3")

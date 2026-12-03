import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from dfire import models  # noqa: E402
from dfire.train import warmup_cosine  # noqa: E402


@pytest.mark.parametrize("arch", models.ARCHITECTURES)
def test_model_returns_one_logit_per_frame(arch):
    model = models.build_model(arch, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 1)


def test_probability_model_applies_sigmoid():
    wrapped = models.ProbabilityModel(torch.nn.Identity())
    out = wrapped(torch.tensor([[0.0], [100.0], [-100.0]]))
    assert out.flatten().tolist() == pytest.approx([0.5, 1.0, 0.0])


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError, match="unknown architecture"):
        models.build_model("resnet18", pretrained=False)


def test_warmup_then_cosine_schedule():
    assert warmup_cosine(0, 10, 100) == pytest.approx(0.1)
    assert warmup_cosine(9, 10, 100) == pytest.approx(1.0)
    assert warmup_cosine(10, 10, 100) == pytest.approx(1.0)
    assert warmup_cosine(55, 10, 100) == pytest.approx(0.5)
    assert warmup_cosine(100, 10, 100) == pytest.approx(0.0, abs=1e-12)
    assert 0.0 <= warmup_cosine(99, 10, 100) < 0.01
    assert not math.isnan(warmup_cosine(0, 1, 1))

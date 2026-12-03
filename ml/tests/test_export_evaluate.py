import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from dfire import dataset, evaluate, export_onnx, models  # noqa: E402


def test_export_has_contract_names_dynamic_batch_and_sigmoid(tmp_path):
    torch.manual_seed(0)
    model = models.build_model("mobilenet_v3_small", pretrained=False).eval()
    checkpoint = tmp_path / "best.pt"
    torch.save({"arch": "mobilenet_v3_small", "state_dict": model.state_dict(), "epoch": 1}, checkpoint)

    info = export_onnx.export(checkpoint, tmp_path / "model.onnx")

    assert info["max_abs_diff_vs_torch"] < 1e-4
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["input"]
    assert [o.name for o in session.get_outputs()] == ["prob"]
    out = session.run(["prob"], {"input": np.zeros((3, 3, 224, 224), dtype=np.float32)})[0]
    assert out.shape == (3, 1)
    assert ((out > 0) & (out < 1)).all()


def metric(f1, miss_rate):
    return {"f1": f1, "miss_rate": miss_rate}


def test_criterion_requires_three_points_of_f1_and_fewer_misses():
    passed = evaluate.criterion({"p_edge_int8": metric(0.85, 0.12), "p_edge_fp32": metric(0.86, 0.11),
                                 "p_cloud": metric(0.88, 0.10)})
    assert passed["cloud_clearly_better"] is True
    assert passed["int8_drop_within_2pp"] is True

    small_gain = evaluate.criterion({"p_edge_int8": metric(0.86, 0.12), "p_edge_fp32": metric(0.89, 0.11),
                                     "p_cloud": metric(0.88, 0.10)})
    assert small_gain["cloud_clearly_better"] is False
    assert small_gain["int8_drop_within_2pp"] is False

    more_misses = evaluate.criterion({"p_edge_int8": metric(0.80, 0.10), "p_edge_fp32": metric(0.80, 0.10),
                                      "p_cloud": metric(0.90, 0.11)})
    assert more_misses["cloud_clearly_better"] is False


def test_predictions_csv_layout(tmp_path):
    record = dataset.FrameRecord(name="a.jpg", split="test", official_split="test", label=1, n_smoke=1, n_fire=0,
                                 file_bytes=1000, image_format="JPEG", width=640, height=360)
    path = tmp_path / "p.csv"
    evaluate.write_predictions([record], {"p_edge_int8": np.array([0.1234567]), "p_cloud": np.array([0.9])}, path)
    lines = path.read_text().splitlines()
    assert lines[0] == "name,split,label,n_smoke,n_fire,file_bytes,image_format,width,height,p_edge_int8,p_cloud"
    assert lines[1] == "a.jpg,test,1,1,0,1000,JPEG,640,360,0.123457,0.900000"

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


def test_criterion_checks_misses_escalation_and_int8_drop():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0])
    edge = np.array([0.9, 0.8, 0.45, 0.4, 0.1, 0.2, 0.55, 0.3, 0.9, 0.1])  # 2 misses, 1 false alarm
    cloud = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.9, 0.1])  # no errors
    report = evaluate.criterion(labels, {"p_edge_fp32": edge, "p_cloud": cloud, "p_edge_int8": edge})
    assert report["cloud_fewer_misses"] is True
    # The 20 % least confident frames (0.45 and 0.55) go to the cloud: one miss and the false alarm are fixed.
    at_20 = next(e for e in report["escalation_of_least_confident"] if e["share"] == 0.2)
    assert at_20["miss_rate"] == 0.2 and at_20["fpr"] == 0.0
    assert report["escalation_20pc_improves_edge"] is True
    assert report["edge_int8_f1_drop_vs_fp32"] == 0.0 and report["int8_drop_within_2pp"] is True


def test_criterion_fails_when_the_cloud_does_not_help():
    labels = np.array([1, 1, 0, 0])
    edge = np.array([0.9, 0.6, 0.4, 0.1])
    report = evaluate.criterion(labels, {"p_edge_fp32": edge, "p_cloud": 1 - edge})
    assert report["cloud_fewer_misses"] is False
    assert report["escalation_20pc_improves_edge"] is False
    assert "int8_drop_within_2pp" not in report


def test_predictions_csv_layout(tmp_path):
    record = dataset.FrameRecord(name="a.jpg", split="test", official_split="test", label=1, n_smoke=1, n_fire=0,
                                 file_bytes=1000, image_format="JPEG", width=640, height=360)
    path = tmp_path / "p.csv"
    evaluate.write_predictions([record], {"p_edge_int8": np.array([0.1234567]), "p_cloud": np.array([0.9])}, path)
    lines = path.read_text().splitlines()
    assert lines[0] == "name,split,label,n_smoke,n_fire,file_bytes,image_format,width,height,p_edge_int8,p_cloud"
    assert lines[1] == "a.jpg,test,1,1,0,1000,JPEG,640,360,0.123457,0.900000"

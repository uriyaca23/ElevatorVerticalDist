"""The algorithm interfaces of both stages, their factories, and the YAML
hyperparameter files every algorithm loads."""
from __future__ import annotations

import pandas as pd
import pytest

import pyramidElevatorDist as P
from pyramidElevatorDist.prediction.algorithms import (
    PREDICT_ALGORITHM_CONFIG,
    PredictAlgorithm,
    PredictionAlgorithm,
    PredictionAlgorithmFactory,
)
from pyramidElevatorDist.segmentation.algorithms import (
    PressureFilterConfig,
    SEGMENT_ALGORITHM_CONFIG,
    SegmentAlgorithm,
    SegmentationAlgorithm,
    SegmentationAlgorithmFactory,
    TemplateMatchConfig,
)

TEMPLATE_MATCH_YAML = SegmentationAlgorithmFactory.get(
    "acc_template_match").HYPERPARAMETERS_PATH
from pyramidElevatorDist.utils.hyperparameters import (
    load_hyperparameters,
    read_hyperparameters,
)
from pyramidElevatorDist.utils.windows import slice_window, stationary_windows

from .conftest import RIDE, T0_MS, make_prs


# --------------------------------------------------------------------------
# Prediction factory + interface
# --------------------------------------------------------------------------

def test_every_enum_value_is_registered():
    assert set(PredictionAlgorithmFactory.names()) == {a.value for a in PredictAlgorithm}
    for name in PredictionAlgorithmFactory.names():
        cls = PredictionAlgorithmFactory.get(name)
        assert issubclass(cls, PredictionAlgorithm)
        assert cls.name == name
        assert PredictionAlgorithmFactory.get(PredictAlgorithm(name)) is cls


def test_create_builds_from_yaml():
    algo = PredictionAlgorithmFactory.create("zupt_accel")
    assert isinstance(algo.config, algo.CONFIG_MODEL)
    assert algo.config.model_dump() == load_hyperparameters(
        algo.HYPERPARAMETERS_PATH, algo.CONFIG_MODEL).model_dump()


def test_create_applies_overrides():
    algo = PredictionAlgorithmFactory.create(
        "trapezoid_accel", overrides={"input_signal": "a_vert"})
    assert algo.config.input_signal == "a_vert"


def test_unknown_name_raises():
    with pytest.raises(P.UnknownAlgorithmError) as ei:
        PredictionAlgorithmFactory.get("nope")
    assert "zupt_accel" in str(ei.value)


def test_register_rejects_a_second_class_for_one_name():
    with pytest.raises(ValueError):
        @PredictionAlgorithmFactory.register(PredictAlgorithm.ZUPT_ACCEL)
        class _Other(PredictionAlgorithm):  # noqa: F841
            pass


def test_register_rejects_a_non_algorithm():
    with pytest.raises(TypeError):
        PredictionAlgorithmFactory.register(PredictAlgorithm.ZUPT_ACCEL)(dict)


def test_the_interface_is_abstract():
    with pytest.raises(TypeError):
        PredictionAlgorithm()  # type: ignore[abstract]


def test_from_config_builds_the_selected_algorithm():
    cfg = PREDICT_ALGORITHM_CONFIG(
        algorithm=PredictAlgorithm.TRAPEZOID_ACCEL,
        overrides={"input_signal": "a_vert", "resample_hz": None,
                   "reconstruct": "Mahony"})
    algo = PredictionAlgorithmFactory.from_config(cfg)
    assert isinstance(algo, PredictionAlgorithmFactory.get("trapezoid_accel"))
    assert (algo.config.input_signal, algo.config.resample_hz,
            algo.config.reconstruct) == ("a_vert", None, "Mahony")
    assert cfg.config_path == algo.HYPERPARAMETERS_PATH
    # Same values the run records as its active_params.
    assert algo.config.model_dump() == cfg.load_params()


def test_the_run_config_selects_only_algorithm_and_overrides():
    """Input preparation lives in each YAML, not on the run config."""
    assert set(PREDICT_ALGORITHM_CONFIG.model_fields) == {
        "algorithm", "overrides"}
    assert set(SEGMENT_ALGORITHM_CONFIG.model_fields) == {
        "algorithm", "overrides"}


@pytest.mark.parametrize("module", [
    "pyramidElevatorDist.prediction.algorithms.predictor",
    "pyramidElevatorDist.segmentation.algorithms.segmenter",
    "pyramidElevatorDist.segmentor",
])
def test_the_old_dispatch_modules_are_gone(module):
    import importlib
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def test_verify_input_runs_before_prediction(ride_acc):
    algo = PredictionAlgorithmFactory.create("barometer_height_diff")
    data = P.PredictionInput(accelerometer=ride_acc, start_time=1.0,
                             end_time=5.0, direction="up")
    with pytest.raises(P.MissingSensorError):
        algo.verifyInput(data)
    with pytest.raises(P.MissingSensorError):
        algo.predictSegment(data)
    algo.verifyInput(data.model_copy(update={"barometer": make_prs()}))


def test_barometer_window_path(ride_acc):
    """predictWindow on the pressure samples alone: always accepted, inf CI
    (the evaluation-harness contract)."""
    out = PredictionAlgorithmFactory.from_config(PREDICT_ALGORITHM_CONFIG(
        algorithm=PredictAlgorithm.BAROMETER_HEIGHT_DIFF,
    )).predictWindow(make_prs(dh_m=3.0))
    assert out.accepted and out.ci_m == float("inf")
    assert out.height_m == pytest.approx(3.0, abs=0.5)


# --------------------------------------------------------------------------
# Segmentation factory + interface
# --------------------------------------------------------------------------

def test_every_segmentation_enum_value_is_registered():
    assert SegmentationAlgorithmFactory.names() == tuple(
        a.value for a in SegmentAlgorithm)
    for name in SegmentationAlgorithmFactory.names():
        cls = SegmentationAlgorithmFactory.get(name)
        assert issubclass(cls, SegmentationAlgorithm)
        assert cls.name == name
        assert SegmentationAlgorithmFactory.get(SegmentAlgorithm(name)) is cls


def test_segmentation_from_config_applies_overrides():
    cfg = SEGMENT_ALGORITHM_CONFIG(
        algorithm=SegmentAlgorithm.ACC_TEMPLATE_MATCH,
        overrides={"min_pair_abs_a": 0.4, "resample_hz": None})
    seg = SegmentationAlgorithmFactory.from_config(cfg)
    assert isinstance(seg.config, TemplateMatchConfig)
    assert (seg.config.min_pair_abs_a, seg.config.resample_hz) == (0.4, None)
    assert cfg.config_path == seg.HYPERPARAMETERS_PATH
    assert seg.config.model_dump() == cfg.load_params()
    assert cfg.load_hyperparameters() == seg.config


def test_segmentation_unknown_name_raises():
    with pytest.raises(P.UnknownAlgorithmError) as ei:
        SegmentationAlgorithmFactory.get("nope")
    assert "acc_template_match" in str(ei.value)


def test_segmentation_register_rejects_bad_classes():
    with pytest.raises(ValueError):
        @SegmentationAlgorithmFactory.register(SegmentAlgorithm.PRESSURE_FILTER)
        class _Other(SegmentationAlgorithm):  # noqa: F841
            pass
    with pytest.raises(TypeError):
        SegmentationAlgorithmFactory.register(
            SegmentAlgorithm.PRESSURE_FILTER)(dict)


def test_the_segmentation_interface_is_abstract():
    with pytest.raises(TypeError):
        SegmentationAlgorithm()  # type: ignore[abstract]


def test_detect_validates_the_ride_table():
    """``detect`` is the research table; its output is schema-checked."""
    seg = SegmentationAlgorithmFactory.create("pressure_filter")
    t = pd.Series(range(0, 60)).astype(float)
    frame = pd.DataFrame({"time": t, "height": (t > 30).astype(float) * 10.0})
    table = seg.detect(frame)
    assert list(table.columns) == [
        "start_ci", "end_ci", "duration", "type", "probability_ci"]


# --------------------------------------------------------------------------
# YAML hyperparameters
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", PredictionAlgorithmFactory.names())
def test_prediction_yaml_covers_its_model_exactly(name):
    cls = PredictionAlgorithmFactory.get(name)
    assert cls.HYPERPARAMETERS_PATH.name == "hyperparameters.yaml"
    assert cls.HYPERPARAMETERS_PATH.parent.exists()
    values = read_hyperparameters(cls.HYPERPARAMETERS_PATH)
    assert set(values) == set(cls.CONFIG_MODEL.model_fields)


@pytest.mark.parametrize("algorithm,model", [
    (SegmentAlgorithm.PRESSURE_FILTER, PressureFilterConfig),
    (SegmentAlgorithm.ACC_TEMPLATE_MATCH, TemplateMatchConfig),
])
def test_segmentation_yaml_covers_its_model_exactly(algorithm, model):
    cls = SegmentationAlgorithmFactory.get(algorithm)
    assert cls.CONFIG_MODEL is model
    assert cls.HYPERPARAMETERS_PATH.name == "hyperparameters.yaml"
    values = read_hyperparameters(cls.HYPERPARAMETERS_PATH)
    assert set(values) == set(model.model_fields)
    cfg = SEGMENT_ALGORITHM_CONFIG(algorithm=algorithm)
    assert isinstance(cfg.load_hyperparameters(), model)
    assert cfg.load_params() == values


def test_every_algorithm_has_its_own_yaml():
    paths = [SegmentationAlgorithmFactory.get(n).HYPERPARAMETERS_PATH
             for n in SegmentationAlgorithmFactory.names()]
    paths += [PredictionAlgorithmFactory.get(n).HYPERPARAMETERS_PATH
              for n in PredictionAlgorithmFactory.names()]
    assert len(set(paths)) == len(paths)
    shared = TEMPLATE_MATCH_YAML.parents[2] / "hyperparameters.yaml"
    assert not shared.exists(), "the old shared segmentation YAML is back"


def test_models_carry_no_defaults():
    """The YAML is the single source of the values."""
    for name in PredictionAlgorithmFactory.names():
        model = PredictionAlgorithmFactory.get(name).CONFIG_MODEL
        assert all(f.is_required() for f in model.model_fields.values()), name
    for model in (PressureFilterConfig, TemplateMatchConfig):
        assert all(f.is_required() for f in model.model_fields.values())


def test_bad_override_is_a_configuration_error():
    with pytest.raises(P.ConfigurationError):
        PredictionAlgorithmFactory.create(
            "zupt_accel", overrides={"alpha": "not a number"})
    with pytest.raises(P.ConfigurationError):
        PredictionAlgorithmFactory.create(
            "zupt_accel", overrides={"no_such_field": 1})


def test_missing_or_broken_file_is_a_configuration_error(tmp_path):
    with pytest.raises(P.ConfigurationError):
        read_hyperparameters(tmp_path / "absent.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [1, 2\n")
    with pytest.raises(P.ConfigurationError):
        read_hyperparameters(bad)
    listed = tmp_path / "list.yaml"
    listed.write_text("- 1\n- 2\n")
    with pytest.raises(P.ConfigurationError):
        read_hyperparameters(listed)


# --------------------------------------------------------------------------
# Window helpers
# --------------------------------------------------------------------------

def _frame(n=11):
    return pd.DataFrame({"timestamp_ms": T0_MS + 1000 * pd.RangeIndex(n),
                         "x": 0.0, "y": 0.0, "z": 9.81})


def test_slice_window_is_inclusive():
    w = slice_window(_frame(), T0_MS, 2.0, 5.0)
    assert list((w["timestamp_ms"] - T0_MS) // 1000) == [2, 3, 4, 5]
    assert list(w.index) == [0, 1, 2, 3]


def test_stationary_windows():
    pre, post = stationary_windows(_frame(), T0_MS, 4.0, 6.0, 2.0)
    assert list((pre["timestamp_ms"] - T0_MS) // 1000) == [2, 3, 4]
    assert list((post["timestamp_ms"] - T0_MS) // 1000) == [6, 7, 8]
    none_pre, _ = stationary_windows(_frame(), T0_MS, -10.0, -5.0, 2.0)
    assert none_pre is None


def test_ride_windows_are_five_seconds(ride_acc):
    """predictSegment calibrates gravity on 5 s windows either side."""
    from pyramidElevatorDist.prediction.algorithms.base import STATIONARY_WINDOW_S
    assert STATIONARY_WINDOW_S == 5.0
    data = P.PredictionInput(accelerometer=ride_acc, start_time=RIDE["t_c1"],
                             end_time=RIDE["t_c2"], direction="up")
    w = PredictionAlgorithm._accelerometer_windows(data)
    span = lambda f: (f["timestamp_ms"].iloc[-1] - f["timestamp_ms"].iloc[0]) / 1000
    assert span(w.pre) == pytest.approx(5.0, abs=0.05)
    assert span(w.post) == pytest.approx(5.0, abs=0.05)
    assert w.ride_gyro is None

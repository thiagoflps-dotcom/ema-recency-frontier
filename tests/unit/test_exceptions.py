"""Tests for custom exceptions."""


from dynpsy.exceptions import (
    ConfigurationError,
    DimensionError,
    DomainError,
    DynPsyError,
    NotImplementedMarcoError,
    OpenDecisionError,
    RunStateError,
    SeedError,
)


def test_open_decision_error_message() -> None:
    exc = OpenDecisionError("D07", "domain of x_t undefined")
    assert "D07" in str(exc)
    assert "OPEN" in str(exc)
    assert exc.decision_id == "D07"
    assert exc.description == "domain of x_t undefined"


def test_open_decision_error_is_dynpsy_error() -> None:
    exc = OpenDecisionError("D01", "R_t undefined")
    assert isinstance(exc, DynPsyError)


def test_not_implemented_marco_error() -> None:
    exc = NotImplementedMarcoError("dynamics", "M2")
    assert "M2" in str(exc)
    assert "dynamics" in str(exc)
    assert isinstance(exc, DynPsyError)


def test_configuration_error() -> None:
    exc = ConfigurationError("config.yaml not found")
    assert isinstance(exc, DynPsyError)


def test_run_state_error() -> None:
    exc = RunStateError("invalid transition")
    assert isinstance(exc, DynPsyError)


def test_seed_error() -> None:
    exc = SeedError("negative seed")
    assert isinstance(exc, DynPsyError)


def test_dimension_error_message() -> None:
    exc = DimensionError("M", expected_shape=(5, 5), actual_shape=(4, 5))
    assert "M" in str(exc)
    assert "(5, 5)" in str(exc)
    assert "(4, 5)" in str(exc)
    assert exc.name == "M"
    assert exc.expected_shape == (5, 5)
    assert exc.actual_shape == (4, 5)
    assert isinstance(exc, DynPsyError)


def test_domain_error_message() -> None:
    exc = DomainError("x", index=2, value=1.5)
    assert "x[2]" in str(exc)
    assert "1.5" in str(exc)
    assert exc.name == "x"
    assert exc.index == 2
    assert exc.value == 1.5
    assert isinstance(exc, DynPsyError)


def test_all_errors_are_exceptions() -> None:
    for cls in (
        DynPsyError,
        OpenDecisionError,
        NotImplementedMarcoError,
        ConfigurationError,
        RunStateError,
        SeedError,
        DimensionError,
        DomainError,
    ):
        assert issubclass(cls, Exception)

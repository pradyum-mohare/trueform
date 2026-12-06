"""Tests for joint angle math, alignment, and smoothing."""

from trueform.core.angles import (
    AngleSmoother,
    Landmark,
    calculate_angle,
    calculate_signed_alignment_angle,
    vertical_inclination_angle,
)


def test_calculate_right_angle() -> None:
    a = Landmark(0.0, 0.0)
    b = Landmark(0.0, 1.0)
    c = Landmark(1.0, 1.0)
    assert abs(calculate_angle(a, b, c) - 90.0) < 1e-4


def test_calculate_straight_angle() -> None:
    a = Landmark(0.0, 0.5)
    b = Landmark(0.5, 0.5)
    c = Landmark(1.0, 0.5)
    assert abs(calculate_angle(a, b, c) - 180.0) < 1e-4


def test_vertical_inclination() -> None:
    lower = Landmark(0.5, 0.8)
    upright = Landmark(0.5, 0.4)
    leaned = Landmark(0.7, 0.6)
    assert abs(vertical_inclination_angle(upright, lower) - 0.0) < 1e-4
    assert abs(vertical_inclination_angle(leaned, lower) - 45.0) < 1e-3


def test_signed_alignment_sag_vs_pike() -> None:
    sh = Landmark(0.2, 0.5)
    ank = Landmark(0.8, 0.5)
    sag_hip = Landmark(0.5, 0.65)
    pike_hip = Landmark(0.5, 0.35)
    assert calculate_signed_alignment_angle(sh, sag_hip, ank) < 160.0
    assert calculate_signed_alignment_angle(sh, pike_hip, ank) > 195.0


def test_angle_smoother_converges() -> None:
    s = AngleSmoother(alpha=0.5)
    assert s.update("k", 100.0) == 100.0
    assert s.update("k", 120.0) == 110.0

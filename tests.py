# court/tests.py

from court.zones import is_in_bounds, is_in_kitchen, which_service_box

def test_corners():
    assert is_in_bounds(0, 0)
    assert is_in_bounds(20, 44)

def test_kitchen():
    assert is_in_kitchen(10, 23)
    assert not is_in_kitchen(10, 30)

def test_service_boxes():
    assert which_service_box(5, 40) == "NEAR_LEFT"
    assert which_service_box(15, 40) == "NEAR_RIGHT"
    assert which_service_box(5, 5) == "FAR_LEFT"
    assert which_service_box(15, 5) == "FAR_RIGHT"
from market_maker import main
from market_maker.events import Side, to_units


def test_entry_point_and_units() -> None:
    assert main([]) == 0
    assert to_units("49744.61", 2) == 4974461
    assert Side.BID.sign == 1 and Side.ASK.other is Side.BID

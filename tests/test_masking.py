import pytest

from sqlagent.masking import ColumnMask, mask_value, parse_column_rules


@pytest.mark.parametrize(
    ("value", "masked"),
    [
        ("usman.dubois1@example.com", "u***@example.com"),
        ("+1 555 974 5105", "+* *** *** **05"),
        ("+44 20 7946 0958", "+** ** **** **58"),
        (12345678, "******78"),
        ("1234", "****"),  # too short to keep any characters
        ("", ""),
        (None, None),
    ],
)
def test_mask_value_hides_content_but_keeps_shape(value: object, masked: object) -> None:
    assert mask_value(value) == masked


def test_column_rules_are_case_insensitive_and_support_wildcards() -> None:
    mask = ColumnMask(["Customers.Email", "*.phone"])
    assert mask.applies("customers", "EMAIL")
    assert mask.applies("suppliers", "phone")
    assert not mask.applies("suppliers", "email")
    assert not mask.applies("customers", "first_name")


@pytest.mark.parametrize("rule", ["email", ".email", "customers.", "a.b.c", ""])
def test_malformed_rules_are_rejected(rule: str) -> None:
    with pytest.raises(ValueError, match="table.column"):
        parse_column_rules([rule])

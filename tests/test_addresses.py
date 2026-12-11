"""Whether two printed addresses name the same branch."""

import pytest

from alibi.normalizers.addresses import branch_clusters, same_branch


@pytest.mark.parametrize(
    "a, b",
    [
        ("TSERIOU 228, NICOSIA", "TSERIOU AVE 228, STROVOLOS Post Code: 2044"),
        ("SPYROU KYPRIANOU 135", "Spirou Kyprianou 135, Limassol Post Code: 3083"),
        (
            "PAVLOU LIASIDE 8, LIMASSOL",
            "8 PAVLOU LIASIDI, 4004 MESA GITONIA, P.O. BOX 12658 , 2251 NICOSIA",
        ),
        ("GERMASOGIA", "GERMASOGIA, FAX."),
        ("Griva Digeni 130, 3101 Limassol", "GRIVA DIGENI 130"),
        (
            "125414, Москва, Петрозаводская ул., д. 12, корп. 1, пом. IVa",
            "125414, Москва г., Петрозаводская ул., дом № 12, корпус 1, пом. IVa",
        ),
    ],
)
def test_one_branch_in_two_spellings(a, b):
    assert same_branch(a, b)
    assert same_branch(b, a)


@pytest.mark.parametrize(
    "a, b",
    [
        # another house number on the same street
        ("Spirou Kyprianou 14, Limassol", "Spirou Kyprianou 135, Limassol"),
        # another street, same city and number
        ("Ariadnis 5, Limassol", "Tseriou 5, Limassol"),
        # a city alone is not a branch
        ("Limassol", "Limassol, Cyprus Nicosia"),
        ("Melis Kolonakiou 6, Limassol", "Melis Kolonaki 8, Limassol"),
        (
            "236011, г. Калининград, ул. О. Кошевого, д. 37А",
            "238590, г. Пионерский, ул. Садовая, д. 3",
        ),
        # the same house number and city, another street
        ("10 Oxford Street, London W1D 1AA", "10 Regent Street, London SW1Y 4PE"),
        ("100 Queen Street West, Toronto, ON", "100 King Street West, Toronto, ON"),
        ("Ленинский проспект, 10, Москва", "Ленинградский проспект, 10, Москва"),
        ("Moda Caddesi No:5, Kadıköy", "Bağdat Caddesi No:5, Kadıköy"),
        ("Leoforos Makariou 10, Limassol", "Leoforos Spyrou Kyprianou 10, Limassol"),
        ("Λεωφόρος Μακαρίου 10, Λεμεσός", "Λεωφόρος Αρχιεπισκόπου 10, Λεμεσός"),
        ("Gedimino prospektas 10, Vilnius", "Savanorių prospektas 10, Vilnius"),
        ("Mariahilfer Straße 10, 1060 Wien", "Währinger Straße 10, 1180 Wien"),
        # no number on either side and no shared street word
        ("GERMASOGIA", "GEORGIOU A' 89A, LIMASSOL"),
    ],
)
def test_two_branches_stay_apart(a, b):
    assert not same_branch(a, b)


@pytest.mark.parametrize(
    "a, b",
    [
        # a Greek postcode printed in groups is not a house number
        ("Tsimiski, 546 24 Thessaloniki", "Tsimiski 12, 54624 Thessaloniki"),
        ("Tsimiski 12, 546 24 Thessaloniki", "Tsimiski, 54624 Thessaloniki"),
        ("Gedimino pr. 9, LT-01103 Vilnius", "Gedimino pr. 9, Vilnius"),
    ],
)
def test_postcode_is_not_a_house_number(a, b):
    assert same_branch(a, b)


def test_branch_clusters_group_transitively():
    clusters = branch_clusters(
        [
            "TSERIOU 228, NICOSIA",
            "SPYROU KYPRIANOU 135",
            "TSERIOU AVE 228, STROVOLOS",
            "Spirou Kyprianou 135, Limassol",
        ]
    )
    assert sorted(len(c) for c in clusters) == [2, 2]

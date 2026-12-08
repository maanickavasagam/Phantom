from phantom.echo.links import check_links, find_links


def verdicts(text):
    return [(d["url"], d["verdict"], d["brand"]) for d in check_links(text)]


def test_spoken_link_with_space_is_rebuilt_and_flagged():
    assert verdicts("Please open the link SBIKYC update.com and enter your account number.") == [
        ("sbikycupdate.com", "likely_fake", "sbi")]


def test_spoken_dot_is_understood():
    assert verdicts("visit sbi kyc update dot com now") == [
        ("sbikycupdate.com", "likely_fake", "sbi")]


def test_official_address_stays_official():
    assert verdicts("go to www.amazon.in for refund") == [("amazon.in", "official", "amazon")]


def test_lookalike_with_path():
    assert verdicts("Open flipkart-sale.co.in/offer please") == [
        ("flipkart-sale.co.in/offer", "likely_fake", "flipkart")]


def test_leading_verb_is_not_part_of_address():
    assert find_links("Your parcel, check indiapost-track.xyz today") == ["indiapost-track.xyz"]


def test_numbers_and_times_are_not_links():
    assert find_links("I paid 500 at 6.30 today in Chennai.") == []


def test_unrelated_site_has_no_brand():
    assert verdicts("go to wikipedia.org") == [("wikipedia.org", "no_brand_link", None)]

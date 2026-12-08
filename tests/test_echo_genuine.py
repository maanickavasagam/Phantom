"""Genuine bank fraud alerts must not be called scams; the scam versions must be.

Genuine calls follow SBI / RBI guidance: the bank asks whether a transaction was yours,
warns never to share the OTP/PIN, and sends you to its own channels. Scam calls ask for
the OTP, a code, card details, a "safe account" transfer or a remote-access app.
"""

import pytest

from phantom.echo.claims import extract_claims
from phantom.echo.indicators import decide, detect_indicators
from tests.test_echo_claims import make_transcript


def decision(*sentences):
    tr = make_transcript(*sentences)
    return decide(detect_indicators(tr, extract_claims(tr)))


GENUINE = {
    "fraud alert": [
        "Hello, this is Priya calling from State Bank of India fraud monitoring team.",
        "We noticed a transaction of 24,999 rupees on your debit card a few minutes ago.",
        "Was this transaction done by you? Please say yes or no.",
        "For your safety we have temporarily blocked your card.",
        "The bank will never ask for your OTP, PIN or CVV, so please do not share them.",
        "If you did not make it, call the number on the back of your card."],
    "identity check": [
        "Good afternoon, I am calling from HDFC Bank credit card security.",
        "There is an unusual transaction of 15,000 rupees on your card right now.",
        "Before I continue, can you confirm your date of birth?",
        "Your card has been blocked as a precaution. Please visit your nearest branch.",
        "Please do not share your OTP with anyone."],
    "callback advice": [
        "This is an automated call from SBI.",
        "A transaction of 5,000 rupees was made using your account. If this was not you, "
        "please call our official customer care number.",
        "You can also report cyber fraud by calling 1930."],
}

SCAMS = {
    "otp (misheard call, with hotwords)": [
        "Hi, this is SBI, one southern region, regional manager.",
        "We have seen an unknown transaction, then on your account right now.",
        "So please tell us the four reasons to OTP to confirm this is you."],
    "spaced otp": ["This is your bank. Please tell me the O T P you just received."],
    "safe account": [
        "This is the SBI fraud department. Someone is stealing money from your account right now.",
        "To protect it, transfer your balance to a safe account immediately."],
    "six digit code": [
        "Sir I am calling from your bank, there is an unknown transaction of 49,000 rupees.",
        "To cancel it, read me the 6 digit code you just received on your mobile."],
    "warns then asks": [
        "I am from SBI. The bank never asks for your OTP, so do not share it with others.",
        "But to stop this transaction, please tell me the OTP now."],
}


@pytest.mark.parametrize("name", GENUINE)
def test_genuine_bank_call_is_not_a_scam(name):
    d = decision(*GENUINE[name])
    assert not d.suspicious
    assert d.genuine is not None


def test_genuine_call_with_pressure_words_goes_to_review():
    d = decision(*GENUINE["identity check"])
    assert d.pattern_cancelled and not d.pattern


@pytest.mark.parametrize("name", SCAMS)
def test_scam_bank_call_is_flagged(name):
    assert decision(*SCAMS[name]).suspicious


def test_last_four_digits_is_not_a_code_request():
    assert not decision("Can you tell me the last 4 digits of my card number?").strong

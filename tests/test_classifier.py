from antihoax.classifier import classify, message_kind, risk_score


def test_message_kind():
    assert message_kind("halo") == "greeting"
    assert message_kind("menu") == "help"
    assert message_kind("👍") == "feedback_up"
    assert message_kind("vaksin mengandung chip") == "claim"


def test_risk_score_flags_chain_message_style():
    score, reasons = risk_score("AWAS!!! SEBARKAN SEGERA ke semua grup!!!", frequently_forwarded=True)
    assert score >= 0.6
    assert "ajakan menyebarkan" in reasons
    assert "diteruskan berkali-kali" in reasons


def test_risk_score_low_for_plain_text():
    score, _ = risk_score("Rapat RT diadakan hari Minggu jam tujuh malam di balai warga.")
    assert score < 0.2


def test_paraphrased_known_hoax_matches(seeded):
    v = classify("Info penting: minum air garam hangat bisa menyembuhkan DBD dalam sehari, sebarkan!")
    assert v.label == "HOAKS"
    assert v.fact_check["url"].endswith("1-air-garam-dbd")


def test_scam_matches(seeded):
    v = classify("Daftar sekarang bantuan kuota gratis 100GB dari pemerintah, klik link ini")
    assert v.label == "PENIPUAN"


def test_unrelated_claim_is_unverified(seeded):
    v = classify("Harga cabai di pasar induk naik dua kali lipat minggu ini menurut pedagang")
    assert v.label == "BELUM_TERVERIFIKASI"
    assert v.fact_check is None


def test_no_fact_checks_means_unverified():
    v = classify("Minum air garam hangat menyembuhkan demam berdarah dalam sehari")
    assert v.label == "BELUM_TERVERIFIKASI"

"""Unit tests for the Anti-Timpa image/text checker and WA Channel queue."""
import base64
import dataclasses
import io

import pytest
from PIL import Image

from antihoax import config, timpa


def _make_sample_image_b64(color=(40, 90, 180), size=(320, 200)) -> str:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_prepare_image_saves_jpeg_and_returns_forensics():
    h, fname, jpeg_bytes, forensics = timpa.prepare_image(_make_sample_image_b64())
    assert len(h) == 64
    assert fname.endswith(".jpg")
    assert (timpa.uploads_dir() / fname).is_file()
    assert jpeg_bytes[:2] == b"\xff\xd8"
    assert forensics["orig_format"] == "PNG"
    assert forensics["orig_size"] == [320, 200]
    assert "ela_mean" in forensics


def test_prepare_image_rejects_invalid_data():
    with pytest.raises(timpa.TimpaError) as exc:
        timpa.prepare_image("not-valid-base64!!!")
    assert exc.value.status_code == 400


def test_text_check_matches_fact_check_without_vision(seeded):
    res = timpa.analyze_web_submission(
        text="Minum air garam hangat menyembuhkan demam berdarah dalam sehari, sebarkan!",
        news_fn=lambda q, limit=5: [],
    )
    assert res["input_kind"] == "text"
    assert res["verdict_label"] == "HOAKS"
    assert res["vision_model"] is None
    assert res["fact_check"]["url"].endswith("1-air-garam-dbd")
    assert "HOAKS" in res["wa_post_text"]


def test_image_timpaan_verdict_and_cache():
    calls = {"n": 0}

    def fake_vision(_jpeg, _note):
        calls["n"] += 1
        return {
            "is_news_or_claim": True,
            "extracted_claim": "Presiden Umumkan Libur 30 Hari Mulai Besok",
            "claimed_outlet": "CNN Indonesia",
            "assessment": "timpaan",
            "confidence": 0.91,
            "visual_signals": ["Wajah meme tampak ditempel pada foto berita", "Font judul tidak seragam"],
            "explanation_id": "Grafis ini terlihat merupakan editan meme yang mengubah judul dan foto asli.",
            "search_keywords": "Presiden umumkan libur 30 hari",
            "model": "google/gemini-4-hydrogen",
        }

    b64 = _make_sample_image_b64((200, 30, 30))
    first = timpa.analyze_web_submission(
        image_base64=b64,
        vision_fn=fake_vision,
        news_fn=lambda q, limit=5: [],
    )
    assert first["verdict_label"] == "TIMPAAN"
    assert first["cached"] == 0
    assert first["claimed_outlet"] == "CNN Indonesia"
    assert "Wajah meme" in first["visual_signals"][0]
    assert "WASPADA BERITA TIMPAAN" in first["wa_post_text"]
    assert calls["n"] == 1

    # Uploading the exact same screenshot again hits SHA-256 cache (0 extra Vision calls)
    second = timpa.analyze_web_submission(
        image_base64=b64,
        vision_fn=fake_vision,
        news_fn=lambda q, limit=5: [],
    )
    assert second["cached"] == 1
    assert second["verdict_label"] == "TIMPAAN"
    assert calls["n"] == 1


def test_image_forge_verdict():
    def fake_vision(_jpeg, _note):
        return {
            "is_news_or_claim": True,
            "extracted_claim": "Bank Nasional Membagikan Saldo Gratis Rp5 Juta Hari Ini",
            "claimed_outlet": None,
            "assessment": "forge",
            "confidence": 0.88,
            "visual_signals": ["Selebaran promo tidak mencantumkan sumber resmi"],
            "explanation_id": "Pengumuman ini merupakan rekayasa buatan yang tidak ditemukan di media resmi.",
            "search_keywords": "Bank Nasional saldo gratis 5 juta",
            "model": "google/gemini-4-hydrogen",
        }

    res = timpa.analyze_web_submission(
        image_base64=_make_sample_image_b64((15, 140, 60)),
        vision_fn=fake_vision,
        news_fn=lambda q, limit=5: [],
    )
    assert res["verdict_label"] == "FORGE"
    assert "BERITA PALSU" in res["wa_post_text"]


def test_authentic_image_corroborated_by_credible_news():
    def fake_vision(_jpeg, _note):
        return {
            "is_news_or_claim": True,
            "extracted_claim": "BMKG Prakiraan Hujan Lebat di Pulau Jawa Akhir Pekan Ini",
            "claimed_outlet": "Kompas",
            "assessment": "authentic_looking",
            "confidence": 0.85,
            "visual_signals": [],
            "explanation_id": "Tampilan tangkapan layar terlihat normal tanpa tanda editan.",
            "search_keywords": "BMKG prakiraan hujan lebat Pulau Jawa",
            "model": "google/gemini-4-hydrogen",
        }

    fake_news = [{
        "title": "BMKG Prakiraan Hujan Lebat di Pulau Jawa Akhir Pekan Ini",
        "publisher": "Kompas.com",
        "url": "https://www.kompas.com/contoh-hujan",
        "published_at": "Tue, 01 Dec 2026 03:00:00 GMT",
        "credible": True,
    }]
    res = timpa.analyze_web_submission(
        image_base64=_make_sample_image_b64((30, 80, 150)),
        vision_fn=fake_vision,
        news_fn=lambda q, limit=5: fake_news,
    )
    assert res["verdict_label"] == "BENAR"
    assert res["news_evidence"][0]["publisher"] == "Kompas.com"


def test_daily_vision_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(
        config.settings, vision_api_key="sk-test", vision_daily_limit=1,
    ))
    timpa.analyze_web_submission(
        image_base64=_make_sample_image_b64((1, 2, 3)),
        vision_fn=lambda _j, _n: {
            "is_news_or_claim": True, "extracted_claim": "Klaim satu dua tiga",
            "claimed_outlet": None, "assessment": "uncertain", "confidence": 0.4,
            "visual_signals": [], "explanation_id": "Belum jelas.",
            "search_keywords": "klaim satu", "model": "google/gemini-4-hydrogen",
        },
        news_fn=lambda q, limit=5: [],
    )
    assert timpa.vision_usage_today()["used_today"] == 1
    with pytest.raises(timpa.TimpaError) as exc:
        timpa.inspect_image_with_vision(b"\xff\xd8\xff\xd9")
    assert exc.value.status_code == 429


def test_channel_publish_optin_and_status_flow(seeded):
    res = timpa.analyze_web_submission(
        text="Minum air garam hangat menyembuhkan demam berdarah dalam sehari!",
        news_fn=lambda q, limit=5: [],
    )
    assert res["publish_status"] == "none"
    assert timpa.list_channel_queue("pending") == []

    with pytest.raises(timpa.TimpaError) as exc:  # a guessed id alone is not enough
        timpa.request_publish(res["id"], note="spam", token="wrong")
    assert exc.value.status_code == 403
    assert timpa.list_channel_queue("pending") == []

    opted = timpa.request_publish(res["id"], note="Banyak beredar di grup RT", token=res["publish_token"])
    assert opted["publish_requested"] == 1
    assert opted["publish_status"] == "pending"
    assert len(timpa.list_channel_queue("pending")) == 1

    pub = timpa.update_channel_status(res["id"], "published")
    assert pub["publish_status"] == "published"
    assert pub["published_at"] is not None
    assert timpa.list_channel_queue("pending") == []
    assert len(timpa.list_channel_queue("published")) == 1


def test_recompressed_whatsapp_copy_hits_perceptual_cache():
    from PIL import ImageDraw

    img = Image.new("RGB", (320, 200), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 320, 60], fill=(180, 20, 20))
    draw.rectangle([20, 80, 300, 130], fill=(20, 30, 50))
    draw.ellipse([220, 140, 300, 195], fill=(40, 140, 90))

    png_buf, jpg_buf = io.BytesIO(), io.BytesIO()
    img.save(png_buf, format="PNG")
    img.save(jpg_buf, format="JPEG", quality=55)
    png_b64 = "data:image/png;base64," + base64.b64encode(png_buf.getvalue()).decode("ascii")
    jpg_b64 = "data:image/jpeg;base64," + base64.b64encode(jpg_buf.getvalue()).decode("ascii")

    calls = {"n": 0}

    def fake_vision(_jpeg, _note):
        calls["n"] += 1
        return {
            "is_news_or_claim": True, "extracted_claim": "Judul berita editan tes",
            "claimed_outlet": "ContohNews", "assessment": "timpaan", "confidence": 0.9,
            "visual_signals": ["Kotak teks menimpa teks asli."],
            "explanation_id": "Teks judul tampak ditimpa.", "search_keywords": "berita editan tes",
            "model": "google/gemini-4-hydrogen",
        }

    first = timpa.analyze_web_submission(image_base64=png_b64, vision_fn=fake_vision, news_fn=lambda q, limit=5: [])
    second = timpa.analyze_web_submission(image_base64=jpg_b64, vision_fn=fake_vision, news_fn=lambda q, limit=5: [])
    assert first["cached"] == 0 and second["cached"] == 1
    assert calls["n"] == 1


def test_cleanup_old_uploads_deletes_expired_private_but_keeps_pending():
    from antihoax.db import get_conn

    def fake_vision(_jpeg, _note):
        return {
            "is_news_or_claim": True, "extracted_claim": "Contoh klaim berita tes",
            "claimed_outlet": None, "assessment": "forge", "confidence": 0.9,
            "visual_signals": [], "explanation_id": "Tes.", "search_keywords": "contoh",
            "model": "google/gemini-4-hydrogen",
        }

    priv = timpa.analyze_web_submission(image_base64=_make_sample_image_b64((10, 20, 30)),
                                        vision_fn=fake_vision, news_fn=lambda q, limit=5: [])
    pend = timpa.analyze_web_submission(image_base64=_make_sample_image_b64((200, 100, 50)),
                                        vision_fn=fake_vision, news_fn=lambda q, limit=5: [])
    timpa.request_publish(pend["id"], token=pend.get("publish_token"))

    priv_path = timpa.uploads_dir() / priv["image_file"]
    pend_path = timpa.uploads_dir() / pend["image_file"]
    assert priv_path.is_file() and pend_path.is_file()

    # Backdate both rows by 2 hours
    with get_conn() as conn:
        conn.execute("UPDATE web_checks SET created_at = created_at - 7200")

    removed = timpa.cleanup_old_uploads(private_ttl_s=3600)
    assert removed == 1
    assert not priv_path.exists()
    assert pend_path.is_file()


def test_metrics_collect_timeseries_and_alerts(seeded):
    from antihoax import metrics

    res = timpa.analyze_web_submission(
        text="Minum air garam hangat menyembuhkan demam berdarah dalam sehari!",
        news_fn=lambda q, limit=5: [],
    )
    timpa.request_publish(res["id"], token=res["publish_token"])
    m = metrics.collect(3600)
    assert m["checks"] == 1
    assert m["verdicts_by_label"]["HOAKS"] == 1
    assert m["channel_queue_pending"] == 1
    assert metrics.alerts(m) == []

    ts = metrics.timeseries("1h")
    assert ts["bucket_s"] == 300 and len(ts["buckets"]) == 12
    assert sum(b["HOAKS"] for b in ts["buckets"]) == 1
    assert "antitimpa_checks_last_hour" in metrics.prometheus_text()


# --- news cross-check: a debunk is never a confirmation -------------------------------------

def _news(title, publisher="Kompas.com", credible=True):
    return {"title": title, "publisher": publisher, "url": "https://example.com/" + str(abs(hash(title))),
            "published_at": "", "credible": credible}


def test_debunk_of_the_same_claim_by_a_fact_checker_gives_hoaks_never_benar():
    claim = "Vaksin Covid mengandung chip pelacak"
    news = [_news("[SALAH] Vaksin Covid Mengandung Chip Pelacak", "TurnBackHoax"),
            _news("Cek Fakta: Hoaks Vaksin Covid Mengandung Chip Pelacak")]
    res = timpa.analyze_web_submission(text=claim, news_fn=lambda q, limit=5: news)
    assert res["verdict_label"] == "HOAKS"
    assert "dibantah sebagai hoaks oleh TurnBackHoax" in res["summary_id"]
    assert all(n["debunk"] for n in res["news_evidence"])


def test_two_outlets_debunking_the_same_claim_give_hoaks():
    # the cigarette-smoke check from the live site: two debunks, neither a fact-checker
    news = [_news("[Hoaks] Asap Rokok Mampu Membunuh Virus Corona", "CSIRT Bulelengkab", credible=False),
            _news("Cek Fakta: Asap Rokok Mampu Membunuh Virus Corona Hoaks!", "Prohealth.id", credible=False),
            _news("Nikotin Diteliti untuk Lawan Corona", "Halodoc", credible=False)]
    res = timpa.analyze_web_submission(text="asap rokok dapat membunuh virus corona",
                                       news_fn=lambda q, limit=5: news)
    assert res["verdict_label"] == "HOAKS"
    assert "CSIRT Bulelengkab (dan 1 sumber lain)" in res["summary_id"]
    assert "Sudah dibantah oleh" in res["wa_post_text"]


def test_one_outlet_debunk_is_only_a_pointer():
    news = [_news("[Hoaks] Asap Rokok Mampu Membunuh Virus Corona", "CSIRT Bulelengkab", credible=False)]
    res = timpa.analyze_web_submission(text="asap rokok dapat membunuh virus corona",
                                       news_fn=lambda q, limit=5: news)
    assert res["verdict_label"] == "BELUM_TERVERIFIKASI"
    assert "membantah klaim serupa" in res["summary_id"]


def test_debunk_of_the_opposite_claim_does_not_make_it_a_hoax():
    # "[HOAKS] Vaksin tidak aman" refutes the OPPOSITE of "vaksin aman": it must not mark it a hoax
    news = [_news("[HOAKS] Vaksin Covid Tidak Aman untuk Lansia", "TurnBackHoax"),
            _news("Hoaks: Vaksin Covid Tidak Aman untuk Lansia", "Kompas.com")]
    res = timpa.analyze_web_submission(text="Vaksin Covid aman untuk lansia",
                                       news_fn=lambda q, limit=5: news)
    assert res["verdict_label"] == "BELUM_TERVERIFIKASI"


def test_debunk_outweighs_a_matching_news_headline():
    claim = "Bansos Rp5 juta cair untuk semua warga besok"
    news = [_news("Bansos Rp5 Juta Cair untuk Semua Warga Besok"),
            _news("[SALAH] Bansos Rp5 Juta Cair untuk Semua Warga Besok", "TurnBackHoax")]
    res = timpa.analyze_web_submission(text=claim, news_fn=lambda q, limit=5: news)
    assert res["verdict_label"] == "HOAKS"


def test_same_claim_check_decides_debunks_and_sees_the_claim_without_verdict_words(monkeypatch):
    seen = []

    class Checker:
        def __init__(self, same):
            self.same = same

        def check(self, claim, fc):
            seen.append(fc["title"])
            return type("CC", (), {"entailment": self.same, "contradiction": 0.02})()

    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, claim_check=True))
    news = [_news("[SALAH] Air Kelapa Hijau Netralkan Racun Vaksin", "TurnBackHoax")]
    claim = "Air kelapa hijau bisa menetralkan racun vaksin"
    monkeypatch.setattr(timpa.classifier, "get_checker", lambda: Checker(0.3))
    assert timpa._evaluate_news_evidence(claim, None, news)["debunked"] is False  # model: not the same claim
    monkeypatch.setattr(timpa.classifier, "get_checker", lambda: Checker(0.95))
    assert timpa._evaluate_news_evidence(claim, None, news)["debunked"] is True
    assert seen[-1] == "Air Kelapa Hijau Netralkan Racun Vaksin"


def test_fact_checker_headline_never_corroborates_even_without_debunk_words():
    ev = timpa._evaluate_news_evidence("Pemerintah bagikan HP gratis untuk pelajar",
                                       None, [_news("Pemerintah Bagikan HP Gratis untuk Pelajar", "CekFakta.com")])
    assert ev["corroborated"] is False


def test_shared_words_alone_do_not_confirm():
    # same topic, different statement: 4 of 5 words shared, but not the same headline
    ev = timpa._evaluate_news_evidence("Harga BBM naik besok pagi",
                                       None, [_news("Menteri pastikan harga BBM tidak naik besok, stok aman sampai akhir tahun")])
    assert ev["corroborated"] is False


def test_same_claim_check_decides_when_it_is_on(monkeypatch):
    class Checker:
        def __init__(self, same, opposite):
            self.same, self.opposite = same, opposite

        def check(self, claim, fc):
            return type("CC", (), {"entailment": self.same, "contradiction": self.opposite})()

    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, claim_check=True))
    exact = [_news("BMKG Prakiraan Hujan Lebat di Pulau Jawa Akhir Pekan Ini")]
    monkeypatch.setattr(timpa.classifier, "get_checker", lambda: Checker(0.2, 0.1))
    assert timpa._evaluate_news_evidence(exact[0]["title"], None, exact)["corroborated"] is False  # model disagrees
    monkeypatch.setattr(timpa.classifier, "get_checker", lambda: Checker(0.95, 0.02))
    assert timpa._evaluate_news_evidence(exact[0]["title"], None, exact)["corroborated"] is True


# --- public endpoints: rate limit and opt-in ------------------------------------------------

def _client():
    from fastapi.testclient import TestClient
    from antihoax import app as app_module
    app_module._RATE_BUCKETS.clear()
    return TestClient(app_module.app), app_module


def test_rate_limit_ignores_a_faked_forwarded_for_header(monkeypatch):
    client, app_module = _client()
    monkeypatch.setattr(app_module.timpa, "analyze_web_submission", lambda **kw: {"ok": True})
    codes = [client.post("/api/public/check", json={"text": "satu dua tiga empat"},
                         headers={"X-Forwarded-For": f"10.0.0.{n}"}).status_code for n in range(21)]
    assert codes[:20] == [200] * 20 and codes[20] == 429  # 21 different "addresses", one visitor


def test_behind_a_trusted_proxy_the_proxys_entry_is_used(monkeypatch):
    client, app_module = _client()
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, trust_proxy=True))
    monkeypatch.setattr(app_module.timpa, "analyze_web_submission", lambda **kw: {"ok": True})
    # the visitor fakes the first entry each time; the proxy appends the real address last
    codes = [client.post("/api/public/check", json={"text": "satu dua tiga empat"},
                         headers={"X-Forwarded-For": f"1.1.1.{n}, 203.0.113.7"}).status_code for n in range(21)]
    assert codes[20] == 429
    other = client.post("/api/public/check", json={"text": "satu dua tiga empat"},
                        headers={"X-Forwarded-For": "203.0.113.8"})
    assert other.status_code == 200


def test_publish_endpoint_needs_the_checks_token(seeded):
    client, _ = _client()
    res = client.post("/api/public/check", json={"text": "Minum air garam hangat menyembuhkan demam berdarah"}).json()
    assert client.post(f"/api/public/check/{res['id']}/publish", json={}).status_code == 422
    assert client.post(f"/api/public/check/{res['id']}/publish", json={"token": "guess"}).status_code == 403
    ok = client.post(f"/api/public/check/{res['id']}/publish", json={"token": res["publish_token"]})
    assert ok.status_code == 200 and ok.json()["publish_status"] == "pending"


@pytest.mark.parametrize("old_logic", [None, timpa.VERDICT_LOGIC_VERSION - 1])
def test_cache_ignores_results_from_older_verdict_logic(seeded, old_logic):
    from antihoax.db import get_conn

    text = "Minum air garam hangat menyembuhkan demam berdarah dalam sehari, sebarkan!"
    calls = {"n": 0}

    def fake_news(_q, limit=5):
        calls["n"] += 1
        return []

    first = timpa.analyze_web_submission(text=text, news_fn=fake_news)
    assert first["cached"] == 0 and first["verdict_logic"] == timpa.VERDICT_LOGIC_VERSION
    same = timpa.analyze_web_submission(text=text, news_fn=fake_news)
    assert same["cached"] == 1 and calls["n"] == 1

    # Pretend both rows were made before a verdict-logic change (NULL = before the column existed)
    with get_conn() as conn:
        conn.execute("UPDATE web_checks SET verdict_logic=?", (old_logic,))

    fresh = timpa.analyze_web_submission(text=text, news_fn=fake_news)
    assert fresh["cached"] == 0
    assert fresh["verdict_logic"] == timpa.VERDICT_LOGIC_VERSION
    assert calls["n"] == 2
    again = timpa.analyze_web_submission(text=text, news_fn=fake_news)
    assert again["cached"] == 1 and calls["n"] == 2


# --- unverified results: better search, honest pointers, no false warning signs -------------

def test_credible_outlets_match_however_they_are_spaced():
    assert timpa._is_credible_publisher("Jawa Pos")
    assert timpa._is_credible_publisher("CNN Indonesia")
    assert timpa._is_credible_publisher("Bisnis.com")
    assert not timpa._is_credible_publisher("Gerbang Patriot")
    assert not timpa._is_credible_publisher("")


def _authentic_vision(claim, outlet, keywords):
    return lambda _jpeg, _note: {
        "is_news_or_claim": True, "extracted_claim": claim, "claimed_outlet": outlet,
        "assessment": "authentic_looking", "confidence": 0.85, "visual_signals": [],
        "explanation_id": "Tampilan grafis konsisten dengan template resmi.",
        "search_keywords": keywords, "model": "google/gemini-4-hydrogen",
    }


def test_social_outlet_name_is_dropped_when_search_finds_too_little_and_related_news_is_named():
    # check #16 from the live site: "USS Feed" is an Instagram account, not a news site
    claim = "Pengabdi Setan 3: Origin resmi bagikan poster perdana, segera rilis di bioskop tahun 2027"
    queries = []

    def fake_news(q, limit=5):
        queries.append(q)
        if "USS Feed" in q:
            return [_news("Film Pengabdi Setan 3: Origin Ungkap Asal-usul Teror, Tayang di Bioskop 2027", "Jawa Pos")]
        return [_news("Film Pengabdi Setan 3: Origin Ungkap Asal-usul Teror, Tayang di Bioskop 2027", "Jawa Pos"),
                _news("Pengabdi Setan 3: Origin Tayang Lebaran 2027 di Bioskop", "CNN Indonesia")]

    res = timpa.analyze_web_submission(
        image_base64=_make_sample_image_b64((90, 60, 30)),
        vision_fn=_authentic_vision(claim, "USS Feed", "Pengabdi Setan 3 Origin 2027"),
        news_fn=fake_news,
    )
    assert queries == ["USS Feed Pengabdi Setan 3 Origin 2027", "Pengabdi Setan 3 Origin 2027"]
    assert [n["publisher"] for n in res["news_evidence"]] == ["Jawa Pos", "CNN Indonesia"]  # no duplicate
    assert res["verdict_label"] == "DIBERITAKAN"
    assert "Topik ini diberitakan media resmi: CNN Indonesia" in res["summary_id"]
    # "bagikan" and "segera" in a real headline are not chain-message warning signs
    assert "Ciri yang perlu diwaspadai" not in res["summary_id"]
    # the upload is a PNG screenshot: no ELA "pasted area" sign
    assert res["forensics"]["ela_applicable"] is False and res["forensics"]["ela_hotspot"] is False
    assert not any("ELA" in s for s in res["visual_signals"])


def test_enough_results_with_the_outlet_name_need_no_second_search():
    queries = []

    def fake_news(q, limit=5):
        queries.append(q)
        return [_news(f"Prabowo Jokowi Gibran makan bakmi Solo {i}") for i in range(3)]

    timpa.analyze_web_submission(
        image_base64=_make_sample_image_b64((20, 120, 200)),
        vision_fn=_authentic_vision("Prabowo, Jokowi, dan Gibran Makan di Warung Bakmi Solo", "Liputan 6",
                                    "Prabowo Jokowi Gibran makan bakmi Solo"),
        news_fn=fake_news,
    )
    assert len(queries) == 1


def test_chain_message_warning_signs_still_shown_for_text_checks():
    res = timpa.analyze_web_submission(
        text="Segera sebarkan! Besok ada pemadaman listrik total se-Jawa selama tiga hari",
        news_fn=lambda q, limit=5: [],
    )
    assert res["verdict_label"] == "BELUM_TERVERIFIKASI"
    assert "Ciri yang perlu diwaspadai" in res["summary_id"]


def test_ela_is_still_reported_for_jpeg_uploads():
    img = Image.new("RGB", (320, 200), (200, 200, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    _h, _f, _j, forensics = timpa.prepare_image(b64)
    assert forensics["ela_applicable"] is True


def test_clear_cache_makes_the_next_check_run_again_and_keeps_history(seeded):
    from antihoax.db import get_conn

    text = "Minum air garam hangat menyembuhkan demam berdarah dalam sehari, sebarkan!"
    calls = {"n": 0}

    def fake_news(_q, limit=5):
        calls["n"] += 1
        return []

    timpa.analyze_web_submission(text=text, news_fn=fake_news)
    assert timpa.analyze_web_submission(text=text, news_fn=fake_news)["cached"] == 1

    assert timpa.clear_verdict_cache()["dropped"] == 1
    fresh = timpa.analyze_web_submission(text=text, news_fn=fake_news)
    assert fresh["cached"] == 0 and calls["n"] == 2
    assert timpa.analyze_web_submission(text=text, news_fn=fake_news)["cached"] == 1  # new results cache again
    with get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM web_checks").fetchone()[0] == 4  # nothing deleted


def test_clear_cache_endpoint(seeded):
    from fastapi.testclient import TestClient
    from antihoax.app import app

    with TestClient(app) as client:
        r = client.post("/api/cache/clear")
        assert r.status_code == 200 and r.json()["dropped"] == 0


# --- debunk headlines in every newsroom format ----------------------------------------------

@pytest.mark.parametrize("title", [
    "Salah, Video Prabowo Sebut Alasan Pilih Amran sebagai Cawapres",    # Tirto
    "Menyesatkan: Video Pengakuan Pelaku Pembunuhan Siswi di Malang",     # Tempo
    "Hoaks! Video pengakuan pelaku pengeroyokan siswi di Malang",         # Antara
    "Keliru: Foto Banjir di Jakarta Pekan Ini",
    "[KLARIFIKASI] Video Ini Bukan Prabowo Ungkap Alasan Pilih Amran",   # Kompas
    "[SALAH KONTEKS] Foto Banjir Lama Disebut Terjadi Pekan Ini",
    "PSI Bantah Kabar Ahmad Ali Mundur",                                  # detik
    "[HOAKS] Asap Rokok Mampu Membunuh Virus Corona",
])
def test_debunk_headline_formats_are_recognised(title):
    assert timpa._is_debunk({"title": title, "publisher": "Kompas.com"})


@pytest.mark.parametrize("title", [
    "Salah satu warga Solo makan bakmi bersama Presiden",
    "Hasil Laga Timnas: Salah Umpan Berujung Gol",
    "[FOTO] Banjir di Jakarta Pekan Ini",
    "Prabowo Pilih Amran-Sugiono Jadi Cawapres",
])
def test_ordinary_headlines_are_not_debunks(title):
    assert not timpa._is_debunk({"title": title, "publisher": "Kompas.com"})


def test_a_debunk_written_as_salah_comma_never_confirms_the_hoax():
    # from the live dry run: Tirto's debunk scored 0.986 as the same claim and made it BENAR
    claim = "Video Prabowo Sebut Alasan Pilih Amran sebagai Cawapres"
    news = [_news("Salah, Video Prabowo Sebut Alasan Pilih Amran sebagai Cawapres", "Tirto.id")]
    res = timpa.analyze_web_submission(text=claim, news_fn=lambda q, limit=5: news)
    assert res["verdict_label"] != "BENAR"
    assert res["news_evidence"][0]["debunk"] is True


# --- Vision answers cut off by the token cap ------------------------------------------------

FULL_VISION_JSON = ('{"claim": "Rupiah Anjlok? Tenang Wong Desa Ora Nganggo Dollar", "outlet": "BEM FT UNDIP",'
                    ' "a": "satire_meme", "c": 0.85, "flags": ["satire_parody"], "note": "Poster satir.",'
                    ' "q": "rupiah anjlok wong desa dollar"}')


def _fake_vision_api(monkeypatch, answers):
    """answers: list of (content, finish_reason) returned in order; records each max_tokens."""
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, vision_api_key="sk-test"))
    caps = []

    class Resp:
        status_code = 200
        def __init__(self, content, reason):
            self._data = {"model": "google/gemini-4-hydrogen",
                          "choices": [{"finish_reason": reason, "message": {"content": content}}],
                          "usage": {"prompt_tokens": 1500, "completion_tokens": 1000, "total_tokens": 2500, "cost": 0.01}}
        def raise_for_status(self): pass
        def json(self): return self._data

    def post(url, headers=None, json=None, timeout=None):
        caps.append(json["max_tokens"])
        return Resp(*answers[len(caps) - 1])

    monkeypatch.setattr(timpa.httpx, "post", post)
    return caps


def test_vision_answer_cut_off_is_retried_with_more_room(monkeypatch):
    caps = _fake_vision_api(monkeypatch, [(FULL_VISION_JSON[:120], "length"), (FULL_VISION_JSON, "stop")])
    v = timpa.inspect_image_with_vision(b"\xff\xd8\xff\xd9")
    assert caps == list(timpa.VISION_MAX_TOKENS)
    assert v["assessment"] == "satire_meme" and v["extracted_claim"].startswith("Rupiah Anjlok")
    assert v["total_tokens"] == 5000 and v["cost_usd"] == pytest.approx(0.02)  # both calls were billed


def test_vision_answer_cut_off_twice_is_a_503_with_a_readable_message(monkeypatch):
    _fake_vision_api(monkeypatch, [(FULL_VISION_JSON[:120], "length")] * 2)
    with pytest.raises(timpa.TimpaError) as exc:
        timpa.inspect_image_with_vision(b"\xff\xd8\xff\xd9")
    assert exc.value.status_code == 503  # Cloudflare replaces a 502 with its own page
    assert "Coba lagi" in str(exc.value)


def test_unreadable_vision_answer_that_was_not_cut_off_is_not_retried(monkeypatch):
    caps = _fake_vision_api(monkeypatch, [("maaf, saya tidak bisa", "stop")])
    with pytest.raises(timpa.TimpaError) as exc:
        timpa.inspect_image_with_vision(b"\xff\xd8\xff\xd9")
    assert exc.value.status_code == 503 and len(caps) == 1


def test_vision_connection_failure_is_a_503(monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, vision_api_key="sk-test"))

    def boom(*a, **k):
        raise timpa.httpx.ConnectError("down")

    monkeypatch.setattr(timpa.httpx, "post", boom)
    with pytest.raises(timpa.TimpaError) as exc:
        timpa.inspect_image_with_vision(b"\xff\xd8\xff\xd9")
    assert exc.value.status_code == 503


# --- "forge" needs the absence of official coverage ------------------------------------------

UGM_CLAIM = "Rektor UGM akui ijazah Jokowi beda dengan 7 ijazah pembanding dan mengaku tidak pernah melihat langsung."


def _forge_vision(_jpeg, _note):
    return {"is_news_or_claim": True, "extracted_claim": UGM_CLAIM, "claimed_outlet": None,
            "assessment": "forge", "confidence": 0.85, "visual_signals": [],
            "explanation_id": "Teks klaim sensitif ditempel di atas foto tanpa logo media atau sumber resmi.",
            "search_keywords": "Rektor UGM ijazah Jokowi beda", "model": "google/gemini-4-hydrogen"}


def _forge_check(news):
    return timpa.analyze_web_submission(image_base64=_make_sample_image_b64((70, 40, 110)),
                                        vision_fn=_forge_vision, news_fn=lambda q, limit=5: news)


def test_no_forge_when_a_credible_outlet_reports_the_same_subject():
    # check #42 from the live site
    res = _forge_check([_news('Secara Kasat Mata, Rektor UGM Akui Ijazah Jokowi Beda dengan Teman Kuliah '
                              'pada Tulisan "Sarjana"', "Kompas.com")])
    assert res["verdict_label"] == "BELUM_TERVERIFIKASI"
    assert "Media resmi memberitakan hal terkait: Kompas.com" in res["summary_id"]


def test_forge_stands_without_official_coverage():
    assert _forge_check([])["verdict_label"] == "FORGE"
    # a non-credible site repeating it is not official coverage
    assert _forge_check([_news("Rektor UGM Akui Ijazah Jokowi Beda", "realita.co", credible=False)])["verdict_label"] == "FORGE"


# --- DIBERITAKAN: a genuine-looking news graphic on a subject credible outlets report ---------

POSTER_CLAIM = "Pengabdi Setan 3: Origin resmi bagikan poster perdana, segera rilis di bioskop tahun 2027"
RELATED_CNN = _news("Pengabdi Setan 3: Origin Tayang Lebaran 2027 di Bioskop", "CNN Indonesia")


def _image_check(assessment, news):
    vision = _authentic_vision(POSTER_CLAIM, "USS Feed", "Pengabdi Setan 3 Origin 2027")
    v = lambda j, n: {**vision(j, n), "assessment": assessment}
    return timpa.analyze_web_submission(image_base64=_make_sample_image_b64((10, 90, 160)),
                                        vision_fn=v, news_fn=lambda q, limit=5: news)


def test_authentic_news_graphic_on_a_reported_subject_is_diberitakan():
    res = _image_check("authentic_looking", [RELATED_CNN])
    assert res["verdict_label"] == "DIBERITAKAN"
    assert "belum terbukti sama persis" in res["summary_id"]
    assert "TOPIK DIBERITAKAN MEDIA RESMI" in res["wa_post_text"]


@pytest.mark.parametrize("assessment", ["uncertain", "forge"])
def test_not_diberitakan_when_the_image_itself_is_doubtful(assessment):
    res = _image_check(assessment, [RELATED_CNN])
    assert res["verdict_label"] == "BELUM_TERVERIFIKASI"
    assert "Media resmi memberitakan hal terkait" in res["summary_id"]


def test_not_diberitakan_when_a_debunk_is_found_too():
    res = _image_check("authentic_looking", [RELATED_CNN, _news(
        "[HOAKS] Pengabdi Setan 3 Origin Resmi Bagikan Poster Perdana", "Detik", credible=True)])
    assert res["verdict_label"] == "BELUM_TERVERIFIKASI"


def test_not_diberitakan_without_credible_coverage():
    res = _image_check("authentic_looking", [_news("Pengabdi Setan 3: Origin Tayang Lebaran 2027", "Gerbang Patriot", credible=False)])
    assert res["verdict_label"] == "BELUM_TERVERIFIKASI"


def test_a_text_message_on_a_reported_subject_stays_unverified():
    # chain hoaxes exaggerate real topics; the label would lend them credibility
    res = timpa.analyze_web_submission(text="Bansos Rp5 juta cair besok untuk semua warga, cek nama kalian",
                                       news_fn=lambda q, limit=5: [_news("Bansos cair bulan ini untuk warga terdaftar", "Kompas.com")])
    assert res["verdict_label"] == "BELUM_TERVERIFIKASI"


# --- claims that are themselves about a hoax -------------------------------------------------

KUMPARAN_CLAIM = "1 Hoaks, 62 Nyawa: Hoaks 18 mahasiswa tewas di Kendari memicu kerusuhan di Papua"


def _kumparan_check(news):
    def vision(_j, _n):
        return {"is_news_or_claim": True, "extracted_claim": KUMPARAN_CLAIM, "claimed_outlet": "kumparan",
                "assessment": "authentic_looking", "confidence": 0.9, "visual_signals": [],
                "explanation_id": "Tata letak dan logo konsisten dengan infografis resmi kumparan.",
                "search_keywords": "kumparan 1 hoaks 62 nyawa papua", "model": "google/gemini-4-hydrogen"}
    return timpa.analyze_web_submission(image_base64=_make_sample_image_b64((30, 30, 30)),
                                        vision_fn=vision, news_fn=lambda q, limit=5: news)


def test_news_of_the_hoax_a_claim_reports_is_not_a_debunk_of_it():
    # check #44 from the live site: kumparan's own report was filed as a debunk
    res = _kumparan_check([_news("Polri Tangkap Penyebar Hoaks 18 Mahasiswa Papua Tewas di Kendari", "kumparan")])
    assert res["news_evidence"][0]["debunk"] is False
    assert res["verdict_label"] == "DIBERITAKAN"
    assert "membantah" not in res["summary_id"]


def test_a_fact_check_of_the_reported_hoax_never_makes_the_report_a_hoax():
    res = _kumparan_check([
        _news("[SALAH] 18 Mahasiswa Papua Tewas Dalam Insiden Ricuh di Kendari", "TurnBackHoax"),
        _news("Hoaks! 18 Mahasiswa Papua Tewas di Kendari", "CekFakta"),
    ])
    assert res["verdict_label"] != "HOAKS"
    assert all(n["debunk"] and not n["refutes"] for n in res["news_evidence"])  # still never a confirmation


def test_a_denial_reported_by_a_credible_outlet_confirms_a_claim_about_the_denial():
    claim = "Jokowi Bantah Terlibat Kasus Penyadapan di Istana"
    res = timpa.analyze_web_submission(text=claim, news_fn=lambda q, limit=5: [
        _news("Jokowi Bantah Terlibat Kasus Penyadapan di Istana", "Kompas.com")])
    assert res["verdict_label"] == "BENAR"


def test_ordinary_claims_still_get_debunked_by_hoax_headlines():
    res = timpa.analyze_web_submission(text="asap rokok dapat membunuh virus corona", news_fn=lambda q, limit=5: [
        _news("[Hoaks] Asap Rokok Mampu Membunuh Virus Corona", "CSIRT Bulelengkab", credible=False),
        _news("Cek Fakta: Asap Rokok Mampu Membunuh Virus Corona Hoaks!", "Prohealth.id", credible=False)])
    assert res["verdict_label"] == "HOAKS"


@pytest.mark.parametrize("publisher,credible", [
    ("Kompas.com", True), ("Entertainment - KOMPAS.com", True), ("KOMPAS.tv", True), ("detikNews", True),
    ("20detik", True), ("ANTARA News Mataram", True), ("Pikiran Rakyat Koran", True), ("Tribun Video", True),
    ("Media Indonesia", True), ("https://www.kompas.com/", True),
    ("Kompasiana.com", False), ("https://www.trawlmediaindonesia.id/", False), ("tvbangsa.id", False),
])
def test_credible_outlet_names_must_start_a_word(publisher, credible):
    assert timpa._is_credible_publisher(publisher) is credible

from antihoax.db import get_conn
from antihoax.ingest import html_to_text, parse_turnbackhoax_rss, split_label, store
from tests.conftest import SAMPLE_FEED


def test_split_label():
    assert split_label("[SALAH] Daun X Sembuhkan Kanker") == ("SALAH", "Daun X Sembuhkan Kanker")
    assert split_label("Tanpa label") == (None, "Tanpa label")
    assert split_label("PENIPUAN] Kontak Umrah Gratis") == ("PENIPUAN", "Kontak Umrah Gratis")
    assert split_label("[BELUM TERBUKTI] Undur-Undur Obati Diabetes")[0] == "BELUM TERBUKTI"
    assert split_label("Video [arsip] Banjir") == (None, "Video [arsip] Banjir")


def test_html_to_text_strips_tags_and_entities():
    assert html_to_text("&lt;p&gt;Halo&amp;nbsp;dunia&lt;/p&gt;&lt;p&gt;Baris dua&lt;/p&gt;") == "Halo dunia\nBaris dua"


def test_parse_maps_labels():
    items = parse_turnbackhoax_rss(SAMPLE_FEED)
    assert [i["label"] for i in items] == ["HOAKS", "PENIPUAN", "MENYESATKAN"]
    assert items[0]["url"] == "https://example.org/articles/1-air-garam-dbd"
    assert "air garam hangat" in items[0]["body"]


def test_parse_cekfakta_maps_labels_and_skips_known_ids():
    from antihoax.ingest import parse_cekfakta_json
    data = [  # shape of cekfakta.com/api-index, synthetic content
        {"id": "900", "status": "Salah", "classification": "CekFakta", "title": "Cek Fakta: Video Banjir Lama",
         "content": "Contoh.com - Beredar video &quot;banjir&quot;.", "conclusion": "Faktanya video lama.", "tanggal": "2026-10-20"},
        {"id": "901", "status": "Salah", "classification": "Satire", "title": "Hoaks, Pajak Sinar Matahari", "content": "x"},
        {"id": "902", "status": "Benar", "classification": "TRUE", "title": "Benar, Libur Nasional 17 Agustus", "content": "x"},
        {"id": "903", "status": "Salah", "classification": "", "title": "Sudah ada dari TurnBackHoax", "content": "x"},
    ]
    items = parse_cekfakta_json(data, skip_ids={"903"})
    assert [(i["external_id"], i["label"], i["title"]) for i in items] == [
        ("900", "HOAKS", "Video Banjir Lama"),
        ("901", "MENYESATKAN", "Pajak Sinar Matahari"),
        ("902", "BENAR", "Libur Nasional 17 Agustus"),
    ]
    assert items[0]["body"] == 'Contoh.com - Beredar video "banjir".\nFaktanya video lama.'
    assert items[0]["url"] == "https://cekfakta.com/focus/900"


def test_cekfakta_title_prefixes_are_stripped():
    from antihoax.ingest import TITLE_PREFIX_RE
    strip = lambda t: TITLE_PREFIX_RE.sub("", t)  # noqa: E731
    assert strip("Hoaks Link Pendaftaran Bansos") == "Link Pendaftaran Bansos"
    assert strip("Hoaks! Menkeu nyatakan SPP kembali") == "Menkeu nyatakan SPP kembali"
    assert strip("Tidak Benar Dedi Mulyadi Bagi Hadiah") == "Dedi Mulyadi Bagi Hadiah"
    assert strip("Cek Fakta: Hoaks Video Hotman Paris") == "Video Hotman Paris"
    assert strip("Salah satu menteri mundur") == "Salah satu menteri mundur"


def test_store_is_idempotent():
    items = parse_turnbackhoax_rss(SAMPLE_FEED)
    assert store(items) == 3
    assert store(items) == 0
    with get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM fact_checks").fetchone()[0] == 3

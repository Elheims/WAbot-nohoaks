import dataclasses

import pytest

from antihoax import classifier, config
from antihoax.db import init_db

# Synthetic feed in TurnBackHoax's RSS shape. Example content, not real fact-checks.
SAMPLE_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
<channel><title>Test feed</title>
<item>
  <title>[SALAH] Minum Air Garam Hangat Menyembuhkan Demam Berdarah dalam Sehari</title>
  <link>https://example.org/articles/1-air-garam-dbd</link>
  <guid isPermaLink="false">1</guid>
  <description>&lt;p&gt;Beredar pesan berantai yang menyebut minum air garam hangat tiga kali sehari
  dapat menyembuhkan demam berdarah dalam satu hari.&lt;/p&gt;&lt;p&gt;Faktanya, tidak ada bukti medis.&lt;/p&gt;</description>
</item>
<item>
  <title>[PENIPUAN] Tautan Pendaftaran Bantuan Kuota Gratis 100GB dari Pemerintah</title>
  <link>https://example.org/articles/2-kuota-gratis</link>
  <guid isPermaLink="false">2</guid>
  <description>&lt;p&gt;Pesan berisi tautan pendaftaran bantuan kuota internet gratis 100GB.
  Tautan tersebut bukan situs resmi pemerintah.&lt;/p&gt;</description>
</item>
<item>
  <title>[MISINFORMASI] Foto Banjir Lama Disebut Terjadi Pekan Ini</title>
  <link>https://example.org/articles/3-foto-banjir</link>
  <guid isPermaLink="false">3</guid>
  <description>&lt;p&gt;Foto banjir yang beredar adalah foto lama dari tahun sebelumnya.&lt;/p&gt;</description>
</item>
</channel></rss>"""


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(
        config.settings,
        db_path=str(tmp_path / "test.db"),
        wa_mode="fake",
        wa_app_secret="",
        admin_token="",
        inline_worker=False,
        ingest_interval_min=0,
        matcher="tfidf",   # no model download in tests; embedding paths use a fake embedder
        match_strong=None,
        match_weak=None,
        claim_check=False,  # the NLI path is tested with a fake checker in test_claimcheck.py
    ))
    monkeypatch.setattr(classifier, "matcher", classifier.Matcher())
    init_db()
    yield


@pytest.fixture
def seeded():
    from antihoax.ingest import parse_turnbackhoax_rss, store
    store(parse_turnbackhoax_rss(SAMPLE_FEED))

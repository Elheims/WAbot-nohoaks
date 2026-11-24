"""Parsers for TurnBackHoax list and article pages, against trimmed copies of
the site's markup (synthetic content)."""
from antihoax.backfill import parse_article, parse_list_page

LIST_HTML = """
<div class="news-card-h-alt flex flex-row">
  <a href="https://turnbackhoax.id/articles/101-salah-contoh-klaim"><img alt=""></a>
  <div class="basis-3/5 flex flex-col gap-1 lg:gap-2">
    <a href="https://turnbackhoax.id/articles/101-salah-contoh-klaim" class="flex flex-col gap-1 lg:gap-2">
      <h2><span class="lg:hidden">[SALAH] Contoh...</span>
          <span class="hidden lg:block">[SALAH] Contoh Klaim Palsu</span></h2>
      <p><span class="xl:hidden">Faktanya...</span>
         <span class="hidden xl:block">Faktanya, klaim ini tidak benar.</span></p>
    </a>
    <div><a href="/articles?category=Politik&page=1">Politik</a>
      <span class="text-light-black">16/10/2026</span></div>
  </div>
</div>
"""

ARTICLE_HTML = """
<article>
  <h1 class="text-3xl">[PENIPUAN] Tautan Bantuan Contoh</h1>
  <p><time datetime="2026-10-16">16/10/2026</time></p>
  <section class="article--main">
    <section class="article-origin custom-styling-editor">
      <strong class="block mb-4">Narasi</strong>
      <div class="quoted"><p>Beredar pesan berisi tautan &ldquo;daftar bantuan&rdquo;.</p></div>
    </section>
    <section class="article-explanation custom-styling-editor">
      <strong class="block mb-4">Penjelasan</strong><div><p>Tautan bukan situs resmi.</p></div>
    </section>
    <section class="article-explanation">
      <strong class="block mb-4">Kesimpulan</strong><div>Faktanya, ini penipuan.</div>
    </section>
    <section class="article-factcheck"><span class="factcheck-result"><strong>Penipuan</strong></span></section>
  </section>
</article>
"""


def test_parse_list_page():
    [item] = parse_list_page(LIST_HTML)
    assert item["id"] == "101"
    assert item["title"] == "Contoh Klaim Palsu" and item["source_label"] == "SALAH"
    assert item["teaser"] == "Faktanya, klaim ini tidak benar."


def test_parse_article_puts_narasi_first():
    a = parse_article(ARTICLE_HTML, "https://turnbackhoax.id/articles/102-x", "102")
    assert a["label"] == "PENIPUAN" and a["title"] == "Tautan Bantuan Contoh"
    assert a["published_at"] == "2026-10-16"
    assert a["body"].splitlines() == [
        "Beredar pesan berisi tautan “daftar bantuan”.",
        "Faktanya, ini penipuan.",
        "Tautan bukan situs resmi.",
    ]

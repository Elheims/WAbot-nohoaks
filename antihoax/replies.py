"""Reply texts (Bahasa Indonesia, WhatsApp formatting: *bold*, _italic_)."""
from antihoax.classifier import Verdict

FOOTER = "\n\n_Dicek otomatis oleh bot. Balas 👍 jika membantu atau 👎 jika keliru._"

HEADERS = {
    "HOAKS": "🚫 *HOAKS*",
    "MENYESATKAN": "⚠️ *MENYESATKAN*",
    "PENIPUAN": "🚨 *PENIPUAN*",
    "BENAR": "✅ *BENAR*",
    "TERKAIT": "📰 *ADA CEK FAKTA TERKAIT*",
}

HELP_TEXT = (
    "👋 Halo! Saya bot pengecek hoaks.\n\n"
    "Teruskan (forward) atau salin pesan yang ingin dicek ke sini, lalu saya cocokkan "
    "dengan database cek fakta (TurnBackHoax/MAFINDO).\n\n"
    "Hasil yang mungkin:\n"
    "🚫 HOAKS · ⚠️ MENYESATKAN · 🚨 PENIPUAN · ✅ BENAR · ❔ BELUM TERVERIFIKASI"
)
UNSUPPORTED_TEXT = (
    "Maaf, saat ini saya baru bisa mengecek *pesan teks* (atau keterangan/caption gambar). "
    "Silakan kirim teksnya."
)
FEEDBACK_THANKS = "Terima kasih atas masukannya 🙏"
FEEDBACK_NOTHING = "Belum ada hasil cek yang bisa dinilai. Kirim pesan yang ingin dicek dulu ya."


def _snippet(text: str | None, limit: int = 280) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def verdict_reply(v: Verdict) -> str:
    if v.fact_check:
        fc = v.fact_check
        verdict_word = {"TERKAIT": "sudah diperiksa"}.get(
            v.label, f"dinyatakan *{v.label}*")
        if v.claim_confirmed:
            # The same-claim check confirmed the message makes this exact claim.
            intro = f"Pesan ini memuat klaim yang {verdict_word} oleh pencek fakta:"
            closing = "_Jangan disebarkan._"
        else:
            # Matched on similarity alone (near-verbatim forward, or the claim check
            # is off): say it *resembles* the claim and ask the reader to compare.
            intro = f"Pesan ini mirip dengan klaim yang {verdict_word} oleh pencek fakta:"
            closing = "_Bandingkan isinya. Jika klaimnya sama, jangan disebarkan._"
        return (
            f"{HEADERS.get(v.label, HEADERS['TERKAIT'])}\n\n"
            f"{intro}\n"
            f"*\"{fc['title']}\"*\n\n"
            f"{_snippet(fc.get('body'))}\n\n"
            f"🔗 Sumber: {fc['url']}\n"
            f"{closing}"
            f"{FOOTER}"
        )

    lines = [
        "❔ *BELUM TERVERIFIKASI*\n",
        "Saya belum menemukan cek fakta untuk pesan ini.",
    ]
    if v.possible_match:
        pm = v.possible_match
        opposite = v.claim is not None and v.claim.contradiction >= 0.9
        # When the message says the opposite of a debunked claim, the fact-check is
        # background reading on the topic, not a near-match.
        heading = "Ada cek fakta tentang topik yang sama" if opposite else "Mungkin terkait"
        lines.append(f"\n{heading}:\n*\"{pm['title']}\"*\n🔗 {pm['url']}")
    if v.risk_reasons:
        lines.append(
            "\nPesan ini punya ciri yang sering muncul pada hoaks: "
            + ", ".join(v.risk_reasons) + "."
        )
    lines.append("\n💡 Sebaiknya *jangan disebarkan dulu* sampai ada sumber resmi.")
    if v.needs_review:
        lines.append("Pesan ini sudah kami teruskan ke tim peninjau.")
    return "\n".join(lines) + FOOTER

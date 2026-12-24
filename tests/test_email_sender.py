from email_sender import markdown_to_html


def test_email_preserves_report_highlights_and_neutral_indicators():
    html = markdown_to_html(
        "## Skrót\n\n"
        "- **CFTC** · **-15.04%** otwartych pozycji\n\n"
        "## Rynki\n\n"
        "NASDAQ +2.00% i [tekst](https://example.com/?change=-1%25)\n\n"
        "## Newsy\n\n"
        "VIX **+7.00%**\n\n"
        "## Prognozy do weryfikacji\n\n"
        '<strong style="color: #f85149;">spadek</strong> · ATR **1.50%**'
    )

    assert '<strong>-15.04%</strong>' in html
    assert '<strong>+7.00%</strong>' in html
    assert '<strong style="color: #f85149;">spadek</strong>' in html
    assert '<strong>1.50%</strong>' in html
    assert '<span class="up" style="color: #7ee787; font-weight: 600;">+2.00%</span>' in html
    assert 'href="https://example.com/?change=-1%25"' in html


def test_sections_become_cards_with_bars_and_vix_gauge():
    html = markdown_to_html(
        "# Raport\n\n## Spółki\n\n| Spółka | Kurs | Dzień |\n|:---|---:|---:|\n"
        "| **MU** | 1.00 USD | **+4.00%** |\n| **XTB** | 1.00 PLN | **-2.00%** |\n| **FPS** | b/d | b/d |\n\n"
        "## Sentyment\n\n**VIX 25.00** · umiarkowana zmienność\n\n"
        "> Raport informacyjny, nie rekomendacja inwestycyjna.\n"
    )
    assert html.count('<div class="card">') == 2
    assert "💼 Spółki</h2>" in html
    assert "margin-left: 50%; width: 50%" in html  # największa zmiana wypełnia pół kolumny
    assert "margin-left: 25%; width: 25%" in html  # spadek rysowany w lewo od środka
    assert html.count("height: 10px; border-radius: 3px") == 2  # b/d bez słupka
    assert 'margin-left: 50%; color: #ffffff; font-size: 12px' in html  # VIX 25 na skali 10-40
    assert html.index("Raport informacyjny") > html.rindex("</div>")

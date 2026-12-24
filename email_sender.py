"""
email_sender.py — Moduł wysyłki raportu rynkowego na e-mail.

Konwertuje raport markdown → HTML z profesjonalnym stylem,
wysyła przez SMTP (Gmail/Outlook).
"""

import re
import smtplib
import ssl
import markdown
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

from market_calendar import warsaw_now

import logging

logger = logging.getLogger(__name__)


# ============================================================
# Styl HTML (dark theme, czytanie na telefonie)
# ============================================================
# Gmail nie ładuje własnych czcionek i często blokuje obrazki, dlatego używamy czcionek
# systemowych, a wykresy rysujemy w HTML.

SERIF = "Georgia, 'Noto Serif', serif"

EMAIL_CSS = f"""
<style>
    body {{
        font-family: Roboto, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background-color: #0b0f17;
        color: #d5dbe5;
        max-width: 600px;
        margin: 0 auto;
        padding: 12px;
        font-size: 16px;
        line-height: 1.5;
        overflow-wrap: break-word;
    }}
    h1 {{
        font-family: {SERIF};
        background-color: #1d4ed8;
        color: #ffffff;
        margin: 0 0 12px;
        padding: 20px 16px;
        border-radius: 12px;
        font-size: 25px;
        line-height: 1.2;
    }}
    .card {{
        background-color: #151b27;
        border-radius: 12px;
        margin: 0 0 12px;
        padding: 14px 16px 6px;
    }}
    h2 {{
        font-family: {SERIF};
        margin: 0 0 10px;
        font-size: 20px;
        line-height: 1.3;
    }}
    p {{
        margin: 0 0 12px;
    }}
    table {{
        border-collapse: collapse;
        width: 100%;
        margin: 0 0 12px;
        font-size: 16px;
        font-variant-numeric: tabular-nums;
    }}
    th {{
        color: #94a0b4;
        padding: 2px 0 4px;
        font-size: 14px;
        font-weight: 400;
        text-align: left;
    }}
    td {{
        padding: 6px 0;
        border-top: 1px solid #263042;
        white-space: nowrap;
    }}
    th + th, td + td {{
        padding-left: 10px;
    }}
    td .up, td .down {{
        padding: 2px 6px;
        border-radius: 6px;
    }}
    td .up {{
        background-color: #12351f;
    }}
    td .down {{
        background-color: #43191c;
    }}
    blockquote {{
        margin: 0 0 8px;
        color: #94a0b4;
        font-size: 14px;
    }}
    blockquote p {{
        margin: 0;
    }}
    strong {{
        color: #ffffff;
    }}
    ul, ol {{
        margin: 0 0 12px;
        padding-left: 20px;
    }}
    li {{
        margin-bottom: 8px;
    }}
    a {{
        color: #7cb7ff;
        text-decoration: underline;
    }}
</style>
"""

# Nagłówek sekcji -> (ikona, kolor nagłówka)
SECTION_STYLES = {
    "Skrót": ("⚡", "#ffd166"),
    "Rynki": ("🌍", "#7cb7ff"),
    "Spółki": ("💼", "#5eead4"),
    "Makro": ("🏦", "#c4a7ff"),
    "Sentyment": ("🌡️", "#ffa66b"),
    "Newsy": ("📰", "#7dd3fc"),
    "Na co patrzeć": ("📅", "#f9a8d4"),
    "Wycena i wskaźniki": ("🔎", "#a3e635"),
    "Prognozy do weryfikacji": ("🔮", "#c4a7ff"),
}
UP, DOWN = "#7ee787", "#ff7b72"
VIX_SCALE = (10, 40)


def colorize_percentages(html: str) -> str:
    """Koloruje podpisane zmiany w tekście, z pominięciem atrybutów HTML."""
    def replace_pct(match):
        value = match.group(0)
        try:
            if float(value.rstrip("%")) == 0.0:
                return value  # +0.00% / -0.00% -> neutralne, bez koloru
        except ValueError:
            return value
        if value.startswith("+"):
            return f'<span class="up" style="color: {UP}; font-weight: 600;">{value}</span>'
        return f'<span class="down" style="color: {DOWN}; font-weight: 600;">{value}</span>'

    return "".join(
        fragment if fragment.startswith("<") else re.sub(r'[+-]\d+(?:\.\d+)?%', replace_pct, fragment)
        for fragment in re.split(r'(<[^>]*>)', html)
    )


def _add_change_bars(section: str) -> str:
    """Dokłada do tabeli spółek kolumnę ze słupkiem: w prawo wzrost, w lewo spadek."""
    row = re.compile(r"(<tr>\s*<td[^>]*>.*?</td>\s*<td[^>]*>.*?</td>)(\s*<td[^>]*>(.*?)</td>\s*</tr>)", re.DOTALL)

    def pct(cell):
        match = re.search(r"[+-]?\d+(?:\.\d+)?(?=%)", cell)
        return float(match.group()) if match else 0.0

    largest = max((abs(pct(match.group(3))) for match in row.finditer(section)), default=0) or 1

    def with_bar(match):
        change = pct(match.group(3))
        width = max(2, round(abs(change) / largest * 50)) if change else 0
        left = 50 if change >= 0 else 50 - width
        bar = (f'<div style="margin-left: {left}%; width: {width}%; height: 10px; border-radius: 3px; '
               f'background-color: {UP if change > 0 else DOWN}; font-size: 0; line-height: 0;">&nbsp;</div>')
        return f'{match.group(1)}<td style="width: 30%;">{bar if width else ""}</td>{match.group(2)}'

    section = re.sub(r"(<th[^>]*>[^<]*</th>\s*</tr>\s*</thead>)", r"<th></th>\1", section, count=1)
    return row.sub(with_bar, section)


def _add_vix_gauge(section: str) -> str:
    """Pasek pod odczytem VIX: zielony do 15, żółty do 25, czerwony wyżej."""
    match = re.search(r"<p><strong>VIX (\d+(?:\.\d+)?)</strong>.*?</p>", section, re.DOTALL)
    if not match:
        return section
    low, high = VIX_SCALE
    position = min(98, max(0, round((float(match.group(1)) - low) / (high - low) * 100)))
    zones = "".join(
        f'<td style="width: {width}%; height: 10px; padding: 0; border: 0; background-color: {color}; '
        f'font-size: 0; line-height: 0;">&nbsp;</td>'
        for width, color in ((17, "#3fb950"), (33, "#e3b341"), (50, "#f85149"))
    )
    gauge = (f'<div style="margin-left: {position}%; color: #ffffff; font-size: 12px; line-height: 1;">▼</div>'
             f'<table role="presentation" style="table-layout: fixed;"><tr>{zones}</tr></table>')
    return section[:match.end()] + gauge + section[match.end():]


def _style_sections(html: str) -> str:
    """Zamienia każdą sekcję h2 w kartę z ikoną i kolorem. Tekst przed pierwszą sekcją zostaje bez zmian."""
    # W zdaniach plus nie zawsze jest dobrą wiadomością (np. inflacja, stres finansowy),
    # więc zielony i czerwony dostają tylko sekcje z kursami.
    colorized = {"Rynki", "Spółki", "Wycena i wskaźniki"}
    head, *sections = re.split(r"(?=<h2>)", html)
    # Stopka (cytat na końcu) nie należy do ostatniej karty.
    footer = ""
    if sections and (match := re.search(r"<blockquote>(?:(?!<h2>).)*Raport informacyjny.*", sections[-1], re.DOTALL)):
        footer, sections[-1] = match.group(), sections[-1][:match.start()]
    result = [head]
    for section in sections:
        name = re.match(r"<h2>([^<]+)</h2>", section)
        name = name.group(1) if name else ""
        if name in colorized:
            section = colorize_percentages(section)
        if name == "Spółki":
            section = _add_change_bars(section)
        elif name == "Sentyment":
            section = _add_vix_gauge(section)
        icon, color = SECTION_STYLES.get(name, ("", "#7cb7ff"))
        section = section.replace("<h2>", f'<h2 style="color: {color};">{icon} '.rstrip() + (" " if icon else ""), 1)
        result.append(f'<div class="card">{section}</div>')
    return "".join([*result, footer])


def markdown_to_html(md_content: str) -> str:
    """Konwertuje markdown raportu na stylizowany HTML email."""
    
    # Konwersja markdown → HTML
    html_body = markdown.markdown(
        md_content,
        extensions=["tables", "fenced_code", "nl2br"],
    )
    
    html_body = _style_sections(html_body)
    
    # Pełny HTML document
    html = f"""<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    {EMAIL_CSS}
</head>
<body>
    {html_body}
</body>
</html>"""
    
    return html


def send_report_email(
    smtp_server: str,
    smtp_port: int,
    smtp_user: str,
    smtp_password: str,
    recipient: str,
    md_report: str,
    subject: str = None,
) -> bool:
    """
    Wysyła raport rynkowy na wskazany adres e-mail.
    
    Args:
        smtp_server: Adres serwera SMTP
        smtp_port: Port SMTP (587 dla TLS)
        smtp_user: Login SMTP (e-mail nadawcy)
        smtp_password: Hasło lub App Password
        recipient: Adres e-mail odbiorcy
        md_report: Treść raportu w markdown
    
    Returns:
        True jeśli wysłano pomyślnie, False w przeciwnym razie.
    """
    
    now = warsaw_now()
    date_str = now.strftime("%d.%m.%Y")
    if subject is None:
        subject = f"📊 Raport Rynkowy — {date_str}"
    
    # Budujemy e-mail multipart (text + html)
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"Market Report <{smtp_user}>"
    msg["To"] = recipient
    
    # Wersja plain text (fallback)
    text_part = MIMEText(md_report, "plain", "utf-8")
    msg.attach(text_part)
    
    # Wersja HTML (główna)
    html_content = markdown_to_html(md_report)
    html_part = MIMEText(html_content, "html", "utf-8")
    msg.attach(html_part)
    
    try:
        context = ssl.create_default_context()
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(smtp_user, smtp_password)
            server.sendmail(smtp_user, recipient, msg.as_string())
        
        logger.info(f"Raport wysłany na {recipient} ({date_str})")
        return True
        
    except smtplib.SMTPAuthenticationError:
        logger.error("Błąd autoryzacji SMTP. Sprawdź login/hasło/App Password.")
        print("        Dla Gmail: https://myaccount.google.com/apppasswords")
        return False
    except smtplib.SMTPException as e:
        logger.error(f"Błąd SMTP: {e}")
        return False
    except Exception as e:
        logger.error(f"Nie udało się wysłać maila: {e}")
        return False


if __name__ == "__main__":
    # Test: generuje HTML i zapisuje lokalnie
    test_md = "# Test Report\n\nTo jest **test** raportu.\n\n| Col1 | Col2 |\n|------|------|\n| A | B |"
    html = markdown_to_html(test_md)
    with open("test_email.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("Zapisano test_email.html — otwórz w przeglądarce aby sprawdzić styl.")

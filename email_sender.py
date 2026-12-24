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
# Styl HTML (dark theme, profesjonalny wygląd)
# ============================================================

EMAIL_CSS = """
<style>
    body {
        font-family: -apple-system, BlinkMacSystemFont, Roboto, 'Segoe UI', sans-serif;
        background-color: #0d1117;
        color: #c9d1d9;
        max-width: 600px;
        margin: 0 auto;
        padding: 16px;
        font-size: 16px;
        line-height: 1.5;
        overflow-wrap: break-word;
    }
    h1 {
        color: #f0f6fc;
        margin: 0 0 16px;
        font-size: 22px;
        line-height: 1.25;
    }
    h2 {
        color: #79c0ff;
        border-top: 1px solid #30363d;
        padding-top: 16px;
        margin: 20px 0 8px;
        font-size: 18px;
        line-height: 1.3;
    }
    p {
        margin: 0 0 12px;
    }
    table {
        border-collapse: collapse;
        width: 100%;
        margin: 0 0 12px;
        font-size: 16px;
        font-variant-numeric: tabular-nums;
    }
    th {
        color: #8b949e;
        padding: 4px 0;
        font-size: 14px;
        font-weight: 400;
        text-align: left;
    }
    td {
        padding: 6px 0;
        border-top: 1px solid #21262d;
    }
    th + th, td + td {
        padding-left: 10px;
    }
    td {
        white-space: nowrap;
    }
    blockquote {
        margin: 16px 0 0;
        color: #8b949e;
        font-size: 14px;
    }
    blockquote p {
        margin: 0;
    }
    strong {
        color: #f0f6fc;
    }
    ul, ol {
        margin: 0 0 12px;
        padding-left: 20px;
    }
    li {
        margin-bottom: 8px;
    }
    a {
        color: #58a6ff;
        text-decoration: underline;
    }
</style>
"""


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
            return f'<span style="color: #7ee787; font-weight: 600;">{value}</span>'
        return f'<span style="color: #f85149; font-weight: 600;">{value}</span>'

    return "".join(
        fragment if fragment.startswith("<") else re.sub(r'[+-]\d+(?:\.\d+)?%', replace_pct, fragment)
        for fragment in re.split(r'(<[^>]*>)', html)
    )


def _colorize_report_sections(html: str) -> str:
    # W zdaniach plus nie zawsze jest dobrą wiadomością (np. VIX, inflacja, pozycje CFTC),
    # więc kolor dostają tylko sekcje z kursami.
    neutral_sections = {"Skrót", "Newsy", "Prognozy do weryfikacji"}
    sections = re.split(r"(?=<h2>)", html)
    result = []
    for section in sections:
        heading = re.match(r"<h2>([^<]+)</h2>", section)
        if heading and heading.group(1) in neutral_sections:
            result.append(section)
        else:
            result.append(colorize_percentages(section))
    return "".join(result)


def markdown_to_html(md_content: str) -> str:
    """Konwertuje markdown raportu na stylizowany HTML email."""
    
    # Konwersja markdown → HTML
    html_body = markdown.markdown(
        md_content,
        extensions=["tables", "fenced_code", "nl2br"],
    )
    
    # Kolorowanie zmian procentowych
    html_body = _colorize_report_sections(html_body)
    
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

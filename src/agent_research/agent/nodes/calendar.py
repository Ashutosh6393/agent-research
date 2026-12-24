import re
from collections.abc import Iterable, Mapping
from uuid import UUID

from agent_research.research.schemas import Evidence, ResearchClaim

from .quality import named_years

OBSERVATORY_CALENDARS = "https://aa.usno.navy.mil/faq/calendars"
OBSERVATORY_CALENDAR_PAGES = {
    OBSERVATORY_CALENDARS,
    "https://aa.usno.navy.mil/faq/leap_years",
}
YEAR_LIST = r"\d{4}(?:, \d{4})*(?:,? and \d{4})?"
CENTURY_EXAMPLE = re.compile(
    rf"(?:(?:for example|therefore), )?the years (?P<common>{YEAR_LIST}) are not leap years, but "
    rf"(?:the year (?P<one>\d{{4}}) is(?: a leap year)?|(?P<many>{YEAR_LIST}) are leap years)\.",
    re.IGNORECASE,
)
FULL_RULE = (
    "every year that is exactly divisible by four is a leap year, except for years that are exactly divisible by 100, "
    "but these centurial years are leap years if they are exactly divisible by 400."
)


def recover_calendar_claims(query: str, questions: Mapping[str, str], evidence: Iterable[Evidence],
                            source_urls: Mapping[UUID, str], *, explain: bool = False) -> list[ResearchClaim]:
    years = named_years(query)
    if not years or not re.search(r"\bgregorian\b", query, re.IGNORECASE) or not re.search(
        r"\bleap years?\b", query, re.IGNORECASE,
    ):
        return []

    question_years = {key: named_years(question) for key, question in questions.items()}
    grounded: dict[str, tuple[bool, UUID, bool]] = {}
    rule_key = None
    wants_rule = explain and bool(re.search(r"\b(?:how|rules?)\b", query, re.IGNORECASE))
    for item in evidence:
        url = source_urls.get(item.source_id)
        if url not in OBSERVATORY_CALENDAR_PAGES:
            continue
        if wants_rule and url == OBSERVATORY_CALENDARS and FULL_RULE in item.content.casefold():
            rule_key = item.evidence_id
        linked_years = set().union(*(question_years.get(key, set()) for key in item.associated_subquestion_ids))
        for part in re.split(r"(?<=[.!?])\s+", item.content):
            match = CENTURY_EXAMPLE.fullmatch(part)
            if match is None:
                continue
            common = named_years(match["common"])
            leap = named_years(match["one"] or match["many"])
            for year in (common | leap) & years & linked_years:
                value = int(year)
                is_leap = value % 4 == 0 and (value % 100 != 0 or value % 400 == 0)
                if (year in leap) != is_leap or (year in common) == is_leap:
                    return []
                century_reason = explain and value % 100 == 0 and "divisible by 400" in item.content.casefold()
                grounded.setdefault(year, (is_leap, item.evidence_id, century_reason))

    if not years <= grounded.keys():
        return []
    claims = []
    for year, (is_leap, key, with_reason) in sorted(grounded.items()):
        status = "a" if is_leap else "not a"
        reason = "" if not with_reason else f" because it is {'not ' if not is_leap else ''}divisible by 400"
        claims.append(ResearchClaim(statement=f"{year} was {status} leap year{reason}.",
                                    evidence_ids=[key], confidence=0.9))
    if rule_key is not None:
        claims.append(ResearchClaim(
            statement="Years divisible by 4 are leap years unless they are century years that are not divisible by 400.",
            evidence_ids=[rule_key], confidence=0.9,
        ))
    return claims

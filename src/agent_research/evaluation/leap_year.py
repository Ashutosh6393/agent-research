import re

from agent_research.research.schemas.common import ResearchData


class LeapYearFact(ResearchData):
    year: int
    is_leap: bool

    @property
    def key(self) -> str:
        return fact_key(self.year, self.is_leap)


def fact_key(year: int, is_leap: bool) -> str:
    return f"[gregorian-leap-year:{year}:{int(is_leap)}]"


GREGORIAN_RULE_KEY = "[gregorian-leap-year-rule]"
GREGORIAN_RULE = re.compile(
    r"(?:(?:in|under|according to) the gregorian calendar,? "
    r"|the gregorian calendar (?:determines|decides) leap years by the rule that )?"
    r"(?:years (?:evenly )?divisible by (?:4|four) are leap years"
    r"|(?:a|each|every) year (?:evenly )?divisible by (?:4|four) is a leap year)"
    r",? (?:with the exception of |except (?:for )?|unless (?:they are |it is a ))"
    r"(?:century|centurial) years? (?:that (?:are|is) )?not (?:evenly )?divisible by (?:400|four hundred)"
)
SPLIT_RULE = re.compile(
    r"(?:(?:in|under|according to) the gregorian calendar,? "
    r"|the gregorian calendar (?:determines|decides) leap years as follows: )?"
    r"(?:a|each|every) year is a leap year if it is (?:evenly |exactly )?divisible by (?:4|four)"
    r",? except (?:for )?years (?:that are )?(?:evenly |exactly )?divisible by (?:100|one hundred)\. "
    r"(?:(?:however|in contrast),? )?(?:(?:these|those) )?(?:century|centurial) years are leap years "
    r"if (?:they are )?(?:also )?(?:evenly |exactly )?divisible by (?:400|four hundred)"
)
YEAR_CLAUSES = re.compile(r"(?:[,;]\s*|\s+)(?:and|but|while|whereas)\s+(?=(?:the year )?\d{4}\b)")
YEAR_STATUS = re.compile(
    r"(?:(?:therefore|thus|so|in contrast|by contrast|conversely|however),? )?(?:the year )?(?P<year>\d{4}) "
    r"(?:(?P<leap>(?:is|was) a leap year|(?:had|has|included|includes) a leap day)"
    r"|(?P<common>(?:is|was) (?:not a leap year|a common year)|(?:isn't|wasn't) a leap year"
    r"|(?:had|has|included|includes) no leap day|(?:did not|didn't) (?:have|include) a leap day))"
    r"(?: (?:because|since|as),? (?P<reason>.+))?"
)
DIVISIBILITY = re.compile(
    r"(?:(?:it|the year) (?:is |was |meets the criteria as |meets the (?:criterion|requirement) of being ))?"
    r"(?P<century>a (?:century|centurial) year )?(?:that (?:is|was) )?"
    r"(?:also )?(?P<negated>not )?(?:evenly |exactly )?divisible by (?P<divisor>4|100|400)"
)
ELIDED_DIVISIBILITY = re.compile(r"(?P<negated>not )?by (?P<divisor>4|100|400)")
CONCESSION = re.compile(r"although ([^,]+), (.+)")


def _valid_divisibility_reason(year: int, is_leap: bool, reason: str) -> bool:
    deciding_divisor = 400 if year % 100 == 0 else 4
    checks: dict[int, bool] = {}
    if concession := CONCESSION.fullmatch(reason):
        # Both sides of a concession assert a fact, so check both.
        reason = " and ".join(concession.groups())
    for index, part in enumerate(re.split(r",? (?:and|but) ", reason)):
        match = DIVISIBILITY.fullmatch(part)
        if match is not None and match["century"] is not None and deciding_divisor != 400:
            return False
        if match is None and index:
            match = ELIDED_DIVISIBILITY.fullmatch(part)
        if match is None:
            return False
        divisor = int(match["divisor"])
        divisible = match["negated"] is None
        if (year % divisor == 0) != divisible:
            return False
        checks[divisor] = divisible
    return checks.get(deciding_divisor) == is_leap


def _sentence_facts(sentence: str) -> tuple[str, ...]:
    if GREGORIAN_RULE.fullmatch(sentence):
        return (GREGORIAN_RULE_KEY,)
    facts = []
    for clause in YEAR_CLAUSES.split(sentence):
        match = YEAR_STATUS.fullmatch(clause)
        if match is None:
            return ()
        year = int(match["year"])
        is_leap = match["leap"] is not None
        if match["reason"] is not None and not _valid_divisibility_reason(year, is_leap, match["reason"]):
            return ()
        facts.append(fact_key(year, is_leap))
    return tuple(facts)


def parse_leap_year_facts(statement: str) -> tuple[str, ...]:
    """Read every sentence, keeping a rule and its explicit exception together."""
    sentences = iter(re.split(r"(?<=[.!?])\s+", statement.replace("’", "'")))
    facts: list[str] = []
    for sentence in sentences:
        parsed = _sentence_facts(sentence.rstrip("."))
        if parsed:
            facts.extend(parsed)
        else:
            pair = f"{sentence} {next(sentences, '')}".rstrip(".")
            if not SPLIT_RULE.fullmatch(pair):
                return ()
            facts.append(GREGORIAN_RULE_KEY)
    return tuple(facts)

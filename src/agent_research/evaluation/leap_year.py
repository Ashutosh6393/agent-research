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
YEAR_CLAUSES = re.compile(r"(?:[,;]\s*|\s+)(?:and|but|while|whereas)\s+(?=(?:the year )?\d{4}\b)")
YEAR_STATUS = re.compile(
    r"(?:(?:therefore|thus|so),? )?(?:the year )?(?P<year>\d{4}) "
    r"(?:(?P<leap>(?:is|was) a leap year|(?:had|has|included|includes) a leap day)"
    r"|(?P<common>(?:is|was) (?:not a leap year|a common year)|(?:isn't|wasn't) a leap year"
    r"|(?:had|has|included|includes) no leap day|(?:did not|didn't) (?:have|include) a leap day))"
    r"(?: (?:because|since) (?P<reason>.+))?"
)
DIVISIBILITY = re.compile(
    r"(?:(?:it|the year) (?:is |was |meets the criteria as ))?"
    r"(?P<century>a (?:century|centurial) year )?(?:that (?:is|was) )?"
    r"(?P<negated>not )?(?:evenly )?divisible by (?P<divisor>4|400)"
)


def parse_leap_year_facts(statement: str) -> tuple[str, ...]:
    """Read a complete rule or explicit year outcomes, including stated reasons."""
    if GREGORIAN_RULE.fullmatch(statement):
        return (GREGORIAN_RULE_KEY,)
    facts = []
    for clause in YEAR_CLAUSES.split(statement.replace("’", "'")):
        match = YEAR_STATUS.fullmatch(clause)
        if match is None:
            return ()
        year = int(match["year"])
        is_leap = match["leap"] is not None
        divisor = 400 if year % 100 == 0 else 4
        if match["reason"] is not None:
            reason = DIVISIBILITY.fullmatch(match["reason"])
            if (reason is None or int(reason["divisor"]) != divisor
                    or (reason["century"] is not None and divisor != 400)
                    or (reason["negated"] is None) != is_leap
                    or (year % divisor == 0) != is_leap):
                return ()
        facts.append(fact_key(year, is_leap))
    return tuple(facts)
